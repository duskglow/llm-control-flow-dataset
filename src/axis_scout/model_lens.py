"""Shared base-model lens, SAE/SVD projection loader, and unified axis registry helpers."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from axis_scout.collect import find_transformer_layers, resolve_model_source, resolve_target_layer
from axis_scout.config import ScoutConfig
from axis_scout.io_utils import read_json, read_jsonl

logger = logging.getLogger(__name__)


def find_final_norm(model: Any) -> Any:
    """Locate the final RMSNorm / LayerNorm module immediately preceding lm_head."""
    candidate_paths = (
        ("model", "norm"),                # Qwen2, Llama, Mistral, Gemma
        ("transformer", "ln_f"),          # GPT-2, GPT-J, Falcon, Qwen1
        ("gpt_neox", "final_layer_norm"), # Pythia / GPT-NeoX
        ("model", "decoder", "final_layer_norm"),  # OPT / BART
        ("transformer", "norm_f"),        # MPT
        ("norm",),                        # Direct attribute
    )
    for path in candidate_paths:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and obj is not None:
            return obj
    raise ValueError("Could not locate final normalization module on model.")


def get_unembedding_weight(model: Any):
    """Return unembedding weight matrix W_U of shape [vocab_size, hidden_dim] (float32 on CPU)."""
    import torch

    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if out_emb is None:
        out_emb = getattr(model, "lm_head", None)
    if out_emb is None or not hasattr(out_emb, "weight"):
        raise ValueError("Could not locate unembedding / lm_head weight matrix on model.")
    return out_emb.weight.detach().to(device="cpu", dtype=torch.float32)


def apply_norm_weight_linearized(
    delta_vecs: Any,
    final_norm: Any,
    rms_denom: float | None = None,
):
    """Apply final RMSNorm/LayerNorm linearly to residual direction(s) delta_vecs [..., D].

    - When ``rms_denom`` is provided (exact DLA linearized around a real final-token residual
      stream's RMS/std), computes ``gamma * (delta_vecs / rms_denom)``.
    - When ``rms_denom`` is None (context-free logit lens for decoder vectors d_i), applies
      ``final_norm`` directly so each unit direction is normalized identically.
    """
    import torch

    x = delta_vecs.to(dtype=torch.float32)
    weight = getattr(final_norm, "weight", None)

    if rms_denom is not None:
        scaled = x / float(max(rms_denom, 1e-8))
        if weight is not None:
            w = weight.detach().to(device=x.device, dtype=torch.float32)
            scaled = scaled * w
        return scaled

    # Context-free projection through the actual norm module (in float32 on CPU for precision).
    eps = float(
        getattr(final_norm, "variance_epsilon", None)
        or getattr(final_norm, "eps", None)
        or 1e-6
    )
    is_layernorm = hasattr(final_norm, "bias") and getattr(final_norm, "bias", None) is not None
    if is_layernorm:
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        normed = (x - mean) * torch.rsqrt(var + eps)
    else:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = x * rms

    if weight is not None:
        w = weight.detach().to(device=x.device, dtype=torch.float32)
        normed = normed * w
    return normed


def compute_final_norm_scale(final_residual_vec: Any, final_norm: Any) -> float:
    """Compute scalar RMS (or LayerNorm std) denominator at the final token position."""
    import torch

    v = final_residual_vec.detach().to(device="cpu", dtype=torch.float32)
    eps = float(
        getattr(final_norm, "variance_epsilon", None)
        or getattr(final_norm, "eps", None)
        or 1e-6
    )
    is_layernorm = hasattr(final_norm, "bias") and getattr(final_norm, "bias", None) is not None
    if is_layernorm:
        var = (v - v.mean()).pow(2).mean()
        return float(torch.sqrt(var + eps).item())
    return float(torch.sqrt(v.pow(2).mean() + eps).item())


def load_base_model_and_tokenizer(
    model_name_or_path: str,
    device_pref: str = "auto",
    dtype_pref: str = "auto",
    local_files_only: bool = False,
) -> tuple[Any, Any, Any]:
    """Load the unquantized base causal LM and tokenizer cleanly, preferring local cache."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from axis_scout.collect import _resolve_device_and_dtype

    device, dtype = _resolve_device_and_dtype(device_pref, dtype_pref)
    source = resolve_model_source(model_name_or_path)

    def _try_load(local_only: bool):
        tok = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
        try:
            mdl = AutoModelForCausalLM.from_pretrained(
                source,
                dtype=dtype,
                local_files_only=local_only,
            )
        except TypeError:
            mdl = AutoModelForCausalLM.from_pretrained(
                source,
                torch_dtype=dtype,
                local_files_only=local_only,
            )
        return tok, mdl

    if local_files_only:
        tokenizer, model = _try_load(True)
    else:
        try:
            tokenizer, model = _try_load(True)
        except Exception:
            tokenizer, model = _try_load(False)

    model.to(device)
    model.eval()
    return model, tokenizer, device


@dataclass
class AxisProjector:
    """Loads Stage 2 SAE or SVD weights to encode residual vectors and map feature directions."""

    method: str
    mean_activation: np.ndarray  # [D], float32
    directions: np.ndarray       # [M, D], float32 unit-norm decoder / component directions
    rms_scale: float = 1.0
    sae_model: Any | None = None
    hidden_dim: int = 0
    num_axes: int = 0

    @classmethod
    def from_out_dir(cls, out_dir: str | Path, method: str | None = None) -> "AxisProjector":
        import torch

        out_path = Path(out_dir)
        stage2_dir = out_path / "stage2_extract"
        manifest_path = stage2_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Stage 2 manifest not found: {manifest_path}")
        manifest = read_json(manifest_path)

        resolved_method = method or str(manifest.get("method", "sae"))
        mean_vec = np.load(stage2_dir / "mean_activation.npy").astype(np.float32)
        hidden_dim = int(mean_vec.shape[0])

        if resolved_method == "sae":
            from axis_scout.sae import build_sae_module

            decomp = manifest.get("decomposition") or {}
            train_log_path = stage2_dir / "sae_train_log.json"
            if train_log_path.exists():
                decomp = read_json(train_log_path)

            bundle = torch.load(stage2_dir / "sae_weights.pt", map_location="cpu", weights_only=True)
            directions = bundle["directions"].to(dtype=torch.float32).numpy()
            state_dict = bundle["state_dict"]
            latent_dim = int(directions.shape[0])
            tied = bool(decomp.get("tied", "W_dec" not in state_dict))
            topk = decomp.get("topk")
            rms_scale = float(decomp.get("rms_scale", 1.0))

            sae = build_sae_module(
                input_dim=hidden_dim,
                latent_dim=latent_dim,
                tied=tied,
                topk=int(topk) if topk is not None else None,
            )
            sae.load_state_dict(state_dict)
            sae.eval()

            return cls(
                method="sae",
                mean_activation=mean_vec,
                directions=directions,
                rms_scale=rms_scale,
                sae_model=sae,
                hidden_dim=hidden_dim,
                num_axes=latent_dim,
            )

        components = np.load(stage2_dir / "svd_components.npy").astype(np.float32)
        return cls(
            method="svd",
            mean_activation=mean_vec,
            directions=components,
            rms_scale=1.0,
            sae_model=None,
            hidden_dim=hidden_dim,
            num_axes=int(components.shape[0]),
        )

    def axis_id_for_index(self, feature_index: int) -> str:
        return f"{self.method}_{feature_index:05d}"

    def encode_residuals(self, hidden_states: np.ndarray, use_sae_encoder: bool = True) -> np.ndarray:
        """Project residual vectors [T, D] onto all axes [T, M]."""
        import torch

        x_centered = np.asarray(hidden_states, dtype=np.float32) - self.mean_activation[None, :]
        if self.method == "sae" and self.sae_model is not None and use_sae_encoder:
            x_scaled = torch.as_tensor(x_centered / self.rms_scale, dtype=torch.float32)
            with torch.no_grad():
                z = self.sae_model.encode(x_scaled).cpu().numpy().astype(np.float32)
            return z
        # Linear dot-product projection onto unit-norm directions (used for SVD or cross-layer checks).
        return (x_centered @ self.directions.T).astype(np.float32)

    def residual_contribution(self, feature_index: int, activation: float) -> np.ndarray:
        """Return the exact residual-stream vector delta h_i contributed by axis feature_index."""
        scale = self.rms_scale if self.method == "sae" else 1.0
        return (float(activation) * scale) * self.directions[int(feature_index)]


def compute_decoder_logit_lens(
    model: Any,
    tokenizer: Any,
    projector: AxisProjector,
    feature_indices: Sequence[int],
    top_k: int = 10,
    batch_size: int = 128,
) -> dict[int, dict[str, list[dict[str, Any]]]]:
    """Project selected decoder vectors d_i through final RMSNorm and W_U.

    Returns ``{feature_index: {"top_promoted": [...], "top_suppressed": [...]}}``
    where each entry has ``token_id``, ``token_str``, and ``logit``.
    """
    import torch

    if not feature_indices:
        return {}

    final_norm = find_final_norm(model)
    w_u = get_unembedding_weight(model)  # [V, D] float32 CPU
    unique_indices = list(dict.fromkeys(int(i) for i in feature_indices))
    results: dict[int, dict[str, list[dict[str, Any]]]] = {}

    with torch.no_grad():
        for start in range(0, len(unique_indices), batch_size):
            batch_idx = unique_indices[start : start + batch_size]
            d_mat = torch.as_tensor(projector.directions[batch_idx], dtype=torch.float32)  # [B, D]
            normed = apply_norm_weight_linearized(d_mat, final_norm, rms_denom=None)
            logits = normed @ w_u.T  # [B, V]
            logits = logits - logits.mean(dim=-1, keepdim=True)

            top_vals, top_ids = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1, largest=True)
            bot_vals, bot_ids = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1, largest=False)

            for row_i, feat_i in enumerate(batch_idx):
                promoted = [
                    {
                        "token_id": int(tid),
                        "token_str": tokenizer.decode([int(tid)], skip_special_tokens=False),
                        "logit": round(float(val), 4),
                    }
                    for val, tid in zip(top_vals[row_i].tolist(), top_ids[row_i].tolist())
                ]
                suppressed = [
                    {
                        "token_id": int(tid),
                        "token_str": tokenizer.decode([int(tid)], skip_special_tokens=False),
                        "logit": round(float(val), 4),
                    }
                    for val, tid in zip(bot_vals[row_i].tolist(), bot_ids[row_i].tolist())
                ]
                results[feat_i] = {
                    "top_promoted": promoted,
                    "top_suppressed": suppressed,
                }

    return results


def load_axis_registry(out_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Build a unified axis registry combining verified labels, flagged unnameables, and functional_pass."""
    out_path = Path(out_dir)
    registry: dict[str, dict[str, Any]] = {}

    # 1. Load verified axes
    for row in read_jsonl(out_path / "labeled_verified.jsonl"):
        aid = row["axis_id"]
        registry[aid] = {
            "axis_id": aid,
            "feature_index": int(row["feature_index"]),
            "method": row.get("method", "sae"),
            "triage": "labeled_verified",
            "label": row.get("label"),
            "description": row.get("description"),
            "category": row.get("category"),
            "verification_metrics": row.get("verification_metrics"),
            "stats": row.get("stats") or {},
            "functional_pass": row.get("functional_pass"),
        }

    # 2. Load flagged unnameable axes
    for row in read_jsonl(out_path / "flagged_unnameable.jsonl"):
        aid = row["axis_id"]
        registry[aid] = {
            "axis_id": aid,
            "feature_index": int(row["feature_index"]),
            "method": row.get("method", "sae"),
            "triage": "flagged_unnameable",
            "flag_reason": row.get("flag_reason"),
            "label": row.get("attempted_label"),
            "description": row.get("attempted_description"),
            "category": row.get("attempted_category"),
            "verification_metrics": row.get("verification_metrics"),
            "stats": row.get("stats") or {},
            "functional_pass": row.get("functional_pass"),
        }

    # 3. Merge any standalone functional pass outputs (newest wins without touching static labels)
    func_path = out_path / "stage3_functional" / "functional_labels.jsonl"
    for frow in read_jsonl(func_path):
        aid = frow["axis_id"]
        fp = frow.get("functional_pass") or {
            k: frow[k]
            for k in (
                "axis_id",
                "identity",
                "pre_state",
                "transition_effect",
                "violating_continuation",
                "role_estimate",
                "confidence",
            )
            if k in frow
        }
        if aid in registry:
            registry[aid]["functional_pass"] = fp
        else:
            feat_idx = frow.get("feature_index")
            if feat_idx is None:
                try:
                    feat_idx = int(aid.split("_")[-1])
                except ValueError:
                    feat_idx = -1
            registry[aid] = {
                "axis_id": aid,
                "feature_index": int(feat_idx),
                "method": aid.split("_")[0] if "_" in aid else "sae",
                "triage": "functional_only",
                "label": None,
                "description": None,
                "category": None,
                "stats": {},
                "functional_pass": fp,
            }

    return registry


def stream_merge_jsonl_field(
    jsonl_path: Path,
    updates_by_axis_id: dict[str, dict[str, Any]],
    field_name: str = "functional_pass",
) -> int:
    """Atomically attach/update a nested field on matching axis_id rows in a large JSONL file.

    Streams line-by-line so multi-tens-of-MB files (like axes.jsonl / flagged_unnameable.jsonl)
    update with minimal memory and never overwrite existing static-pass fields.
    """
    if not jsonl_path.exists() or not updates_by_axis_id:
        return 0

    tmp_path = jsonl_path.with_suffix(jsonl_path.suffix + ".tmp")
    updated_count = 0
    with jsonl_path.open("r", encoding="utf-8") as src, tmp_path.open("w", encoding="utf-8") as dst:
        for line in src:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            aid = obj.get("axis_id")
            if aid in updates_by_axis_id:
                obj[field_name] = updates_by_axis_id[aid]
                updated_count += 1
            dst.write(json.dumps(obj, ensure_ascii=False) + "\n")

    os.replace(tmp_path, jsonl_path)
    return updated_count


def resolve_run_model_and_layer(cfg: ScoutConfig) -> tuple[str, int]:
    """Read target model & layer from Stage 1 manifest if not explicitly overridden."""
    manifest_path = cfg.stage1_dir / "manifest.json"
    model_name = cfg.model
    layer = cfg.layer
    if manifest_path.exists():
        m1 = read_json(manifest_path)
        if m1.get("model") and model_name == ScoutConfig.model:
            model_name = str(m1["model"])
        if layer is None and m1.get("target_layer") is not None:
            layer = int(m1["target_layer"])
    if layer is None:
        layer = 12
    return model_name, layer


__all__ = [
    "AxisProjector",
    "apply_norm_weight_linearized",
    "compute_decoder_logit_lens",
    "compute_final_norm_scale",
    "find_final_norm",
    "find_transformer_layers",
    "get_unembedding_weight",
    "load_axis_registry",
    "load_base_model_and_tokenizer",
    "resolve_run_model_and_layer",
    "resolve_target_layer",
    "stream_merge_jsonl_field",
]
