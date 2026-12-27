"""Part 2: Per-token prefill axis tracer with Direct Logit Attribution and KV-cache ablations."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from axis_scout.collect import find_transformer_layers, resolve_num_layers
from axis_scout.config import ScoutConfig
from axis_scout.io_utils import ensure_dir, utc_now_iso, write_json_atomic
from axis_scout.model_lens import (
    AxisProjector,
    apply_norm_weight_linearized,
    compute_final_norm_scale,
    find_final_norm,
    get_unembedding_weight,
    load_axis_registry,
    load_base_model_and_tokenizer,
    resolve_run_model_and_layer,
)

logger = logging.getLogger(__name__)

DEFAULT_TRACE_PROMPT = "Why is the sky blue?"


def _slugify_prompt(prompt: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", prompt.strip()).strip("_").lower()
    return (slug[:max_len] or "prompt").strip("_")


def _extract_known_axis_meta(entry: dict[str, Any]) -> dict[str, Any]:
    """Normalize display metadata for a known axis (verified static label and/or functional_pass)."""
    fp = entry.get("functional_pass")
    has_verified = entry.get("triage") == "labeled_verified"
    has_fp = isinstance(fp, dict) and bool(fp.get("identity"))

    if has_verified and has_fp:
        source = "verified+functional_pass"
    elif has_fp:
        source = "functional_pass"
    elif has_verified:
        source = "verified"
    else:
        source = "unlabeled"

    if has_fp:
        identity = str(fp.get("identity", ""))
        transition_effect = str(fp.get("transition_effect", ""))
        pre_state = str(fp.get("pre_state", ""))
        role_estimate = str(fp.get("role_estimate", "mixed"))
        confidence = str(fp.get("confidence", "unknown"))
    elif has_verified:
        identity = str(entry.get("label") or "")
        transition_effect = str(entry.get("description") or "")
        pre_state = ""
        role_estimate = f"static:{entry.get('category') or 'verified'}"
        vm = entry.get("verification_metrics") or {}
        bal_acc = vm.get("balanced_accuracy")
        confidence = f"bal_acc={bal_acc:.2f}" if isinstance(bal_acc, (int, float)) else "verified"
    else:
        identity = str(entry.get("label") or "UNNAMEABLE")
        transition_effect = str(entry.get("description") or "")
        pre_state = ""
        role_estimate = "unlabeled"
        confidence = str(entry.get("flag_reason") or "unlabeled")

    return {
        "axis_id": str(entry["axis_id"]),
        "feature_index": int(entry["feature_index"]),
        "source": source,
        "identity": identity,
        "pre_state": pre_state,
        "transition_effect": transition_effect,
        "role_estimate": role_estimate,
        "confidence": confidence,
        "static_label": entry.get("label"),
        "functional_pass": fp,
    }


def _select_known_axes(registry: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition registry into known/labeled axes (verified or functional_pass) vs unlabeled flagged axes."""
    known: list[dict[str, Any]] = []
    unlabeled: list[dict[str, Any]] = []
    for entry in registry.values():
        if entry.get("feature_index", -1) < 0:
            continue
        meta = _extract_known_axis_meta(entry)
        if meta["source"] != "unlabeled":
            known.append(meta)
        else:
            unlabeled.append(meta)
    known.sort(key=lambda m: m["feature_index"])
    unlabeled.sort(key=lambda m: m["feature_index"])
    return known, unlabeled


def _compute_kl_and_deltas(
    base_logits: np.ndarray,
    ablated_logits: np.ndarray,
    top15_ids: Sequence[int],
    tokenizer: Any,
) -> dict[str, Any]:
    """Compute forward KL(p_base || p_ablated) and probability/logit deltas on top-15 tokens."""
    b = np.asarray(base_logits, dtype=np.float64)
    a = np.asarray(ablated_logits, dtype=np.float64)

    b_shift = b - np.max(b)
    log_p = b_shift - np.log(np.sum(np.exp(b_shift)))
    p = np.exp(log_p)

    a_shift = a - np.max(a)
    log_q = a_shift - np.log(np.sum(np.exp(a_shift)))
    q = np.exp(log_q)

    kl = float(np.sum(p * (log_p - log_q)))
    kl = max(0.0, kl)

    top1_id = int(top15_ids[0])
    top1_prob_delta = float(q[top1_id] - p[top1_id])
    top1_logit_delta = float(a[top1_id] - b[top1_id])

    shifts: list[dict[str, Any]] = []
    for tid in top15_ids:
        t = int(tid)
        shifts.append(
            {
                "token_id": t,
                "token_str": tokenizer.decode([t], skip_special_tokens=False),
                "base_prob": round(float(p[t]), 6),
                "ablated_prob": round(float(q[t]), 6),
                "prob_delta": round(float(q[t] - p[t]), 6),
                "logit_delta": round(float(a[t] - b[t]), 4),
            }
        )

    biggest_drop = min(shifts, key=lambda s: s["prob_delta"])
    biggest_rise = max(shifts, key=lambda s: s["prob_delta"])

    return {
        "kl_divergence": round(kl, 6),
        "top1_token_str": tokenizer.decode([top1_id], skip_special_tokens=False),
        "top1_prob_delta": round(top1_prob_delta, 6),
        "top1_logit_delta": round(top1_logit_delta, 4),
        "biggest_drop": biggest_drop,
        "biggest_rise": biggest_rise,
        "top15_shifts": shifts,
    }


def _run_prefill_capture(
    model: Any,
    input_ids: Any,
    layers_to_capture: Sequence[int],
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Run a single raw prefill pass and capture residual states at chosen layers + final logits."""
    import torch

    layers = find_transformer_layers(model)
    captured: dict[int, np.ndarray] = {}
    handles = []

    if layers is not None:
        final_layer_idx = len(layers) - 1
        all_capture = sorted(set(list(layers_to_capture) + [final_layer_idx]))

        for lidx in all_capture:
            def _make_hook(layer_i: int):
                def _hook(_mod, _inp, output):
                    tensor = output[0] if isinstance(output, (tuple, list)) else output
                    captured[layer_i] = tensor[0].detach().to(device="cpu", dtype=torch.float32).numpy()
                return _hook

            handles.append(layers[lidx].register_forward_hook(_make_hook(lidx)))

        try:
            with torch.no_grad():
                out = model(input_ids=input_ids, use_cache=False)
            final_logits = out.logits[0, -1].detach().to(device="cpu", dtype=torch.float32).numpy()
            final_resid = captured[final_layer_idx][-1]
            return captured, final_resid, final_logits
        finally:
            for h in handles:
                h.remove()

    # Fallback using output_hidden_states=True
    with torch.no_grad():
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    for lidx in layers_to_capture:
        captured[lidx] = out.hidden_states[lidx + 1][0].detach().to(device="cpu", dtype=torch.float32).numpy()
    final_resid = out.hidden_states[-1][0, -1].detach().to(device="cpu", dtype=torch.float32).numpy()
    final_logits = out.logits[0, -1].detach().to(device="cpu", dtype=torch.float32).numpy()
    return captured, final_resid, final_logits


def _run_single_axis_ablation(
    model: Any,
    input_ids: Any,
    target_layer: int,
    token_pos: int,
    delta_vec: np.ndarray,
    device: Any,
) -> np.ndarray:
    """Zero-ablate one axis at (target_layer, token_pos) and return final-token logits."""
    import torch

    layers = find_transformer_layers(model)
    if layers is None:
        raise RuntimeError("Single-layer ablation requires hookable transformer layers.")

    delta_cpu = torch.as_tensor(delta_vec, dtype=torch.float32)

    def _ablate_hook(_mod, _inp, output):
        if isinstance(output, tuple):
            h = output[0].clone()
            h[:, token_pos, :] = h[:, token_pos, :] - delta_cpu.to(device=h.device, dtype=h.dtype)
            return (h,) + output[1:]
        h = output.clone()
        h[:, token_pos, :] = h[:, token_pos, :] - delta_cpu.to(device=h.device, dtype=h.dtype)
        return h

    handle = layers[target_layer].register_forward_hook(_ablate_hook)
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        return out.logits[0, -1].detach().to(device="cpu", dtype=torch.float32).numpy()
    finally:
        handle.remove()


def _escape_md(text: str, max_len: int = 75) -> str:
    flat = " ".join(str(text).split()).replace("|", "\\|")
    if len(flat) > max_len:
        flat = flat[: max_len - 3].rstrip() + "..."
    return flat


def _tokenize_with_optional_prefix(
    tokenizer: Any,
    prompt: str,
    prepend_bos: bool = False,
    prepend_newline: bool = False,
) -> tuple[list[int], list[str], int, str | None]:
    """Tokenize raw prompt with optional dummy prefix token(s) to absorb pos-0 attention sink.

    Returns ``(token_ids, token_strs, n_prefix_tokens, prefix_description)``.
    """
    if prepend_bos and prepend_newline:
        raise ValueError("Choose at most one of --prepend-bos or --prepend-newline.")

    raw_ids = [int(t) for t in tokenizer.encode(prompt, add_special_tokens=False)]
    prefix_ids: list[int] = []
    prefix_desc: str | None = None

    if prepend_bos:
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is not None:
            prefix_ids = [int(bos_id)]
            prefix_desc = f"bos_token_id={bos_id} ({tokenizer.decode([int(bos_id)], skip_special_tokens=False)!r})"
        else:
            # Qwen2.5 base has bos_token_id=None; fall back to eos_token_id (<|endoftext|>).
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if eos_id is None:
                raise ValueError("Tokenizer has neither bos_token_id nor eos_token_id for --prepend-bos.")
            prefix_ids = [int(eos_id)]
            prefix_desc = (
                f"eos_fallback_bos_id={eos_id} "
                f"({tokenizer.decode([int(eos_id)], skip_special_tokens=False)!r}; tokenizer.bos_token_id is None)"
            )
    elif prepend_newline:
        nl_ids = [int(t) for t in tokenizer.encode("\n", add_special_tokens=False)]
        prefix_ids = nl_ids
        prefix_desc = f"newline={nl_ids} ({[tokenizer.decode([i], skip_special_tokens=False) for i in nl_ids]!r})"

    all_ids = prefix_ids + raw_ids
    if not all_ids:
        raise ValueError(f"Prompt tokenized to zero tokens: {prompt!r}")
    all_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in all_ids]
    return all_ids, all_strs, len(prefix_ids), prefix_desc


def _md_code_tok(token_str: str) -> str:
    """Format a token repr safely inside a Markdown table code span (escaping pipes)."""
    return repr(token_str).replace("|", "\\|")


def render_trace_markdown(trace: dict[str, Any]) -> str:
    """Render a clean Markdown summary of the prefill trace, DLA, and KV-cache ablations."""
    sink_tokens = [t for t in trace["tokens"] if t.get("is_attention_sink")]
    sink_positions = [int(t["pos"]) for t in sink_tokens]
    lines: list[str] = [
        f"# Prefill Axis Trace: `{trace['prompt']}`",
        "",
        f"- **Base Model:** `{trace['model']}` (raw prefill, no chat template)",
        f"- **Target Middle Layer:** `{trace['target_layer']}` | **Checkpoints:** `{trace['checkpoint_layers']}`",
        f"- **Tokens ({len(trace['tokens'])}):** "
        + " ".join(f"`[{t['pos']}]{t['token_str']!r}`" for t in trace["tokens"]),
        f"- **Known Axes Projected:** `{trace['n_known_axes']}` "
        f"(verified=`{trace['n_verified_axes']}`, functional_pass=`{trace['n_functional_axes']}`)",
    ]
    if trace.get("prefix_applied"):
        shifted = trace.get("sink_shifted_to_prefix")
        lines.append(
            f"- **Prefix Prepended:** `{trace['prefix_applied']}` "
            f"(sink shifted onto dummy prefix: `{shifted}`)"
        )
    if sink_tokens:
        sink_desc = ", ".join(
            f"`[{t['pos']}]{t['token_str']!r}` (L2={t.get('residual_l2_norm', 0.0):.1f})"
            for t in sink_tokens
        )
        lines.append(
            f"- **Attention-Sink Mask:** Excluded {sink_desc} from summary tables, DLA boosters/suppressors, "
            "unlabeled rankings, and default KV ablations (retained in JSON `tokens` with `is_attention_sink: true`)."
        )
    lines.extend(
        [
            "",
            "## Per-Token Trace & Final-Token Impact (Non-Sink Tokens)",
            "",
            "| Pos | Token (L2) | Top Firing Known Axes (act) | Role / Transition | Impact on Final Next-Token Logits |",
            "| ---: | --- | --- | --- | --- |",
        ]
    )

    # Index ablation results by (pos, axis_id) and DLA by (pos, axis_id) for concise table lookup.
    ablation_map: dict[tuple[int, str], dict[str, Any]] = {
        (int(a["token_pos"]), str(a["axis_id"])): a for a in trace.get("kv_ablations", [])
    }
    dla_map: dict[tuple[int, str], dict[str, Any]] = {
        (int(d["token_pos"]), str(d["axis_id"])): d for d in trace.get("dla_contributions", [])
    }

    for tok in trace["tokens"]:
        if tok.get("is_attention_sink"):
            continue
        pos = int(tok["pos"])
        norm_val = tok.get("residual_l2_norm")
        tok_label = (
            f"`{_md_code_tok(tok['token_str'])}` ({norm_val:.1f})"
            if isinstance(norm_val, (int, float))
            else f"`{_md_code_tok(tok['token_str'])}`"
        )
        top_axes = tok.get("top_known_axes") or []
        if not top_axes:
            lines.append(f"| {pos} | {tok_label} | _(none firing)_ | — | — |")
            continue

        for rank_i, ax in enumerate(top_axes):
            aid = ax["axis_id"]
            pos_cell = str(pos) if rank_i == 0 else ""
            tok_cell = tok_label if rank_i == 0 else ""
            axis_cell = f"`{aid}` ({ax['activation']:.2f}): {_escape_md(ax['identity'], 42)}"
            role_cell = f"`{ax['role_estimate']}` — {_escape_md(ax['transition_effect'], 48)}"

            impacts: list[str] = []
            dla = dla_map.get((pos, aid))
            if dla:
                top_b = (dla.get("top_boosted") or [None])[0]
                top_s = (dla.get("top_suppressed") or [None])[0]
                if top_b and top_b["logit_delta"] > 0:
                    impacts.append(f"DLA +{top_b['logit_delta']:.2f} {top_b['token_str']!r}")
                if top_s and top_s["logit_delta"] < 0:
                    impacts.append(f"DLA {top_s['logit_delta']:.2f} {top_s['token_str']!r}")
            abl = ablation_map.get((pos, aid))
            if abl:
                impacts.append(
                    f"Abl KL={abl['kl_divergence']:.4f}, Δp(top1)={abl['top1_prob_delta']:+.4f} [{abl['empirical_role']}]"
                )
            impact_cell = "; ".join(impacts) if impacts else "—"
            lines.append(f"| {pos_cell} | {tok_cell} | {axis_cell} | {role_cell} | {_escape_md(impact_cell, 85)} |")

    # Top-15 Base Predictions
    lines.extend(
        [
            "",
            f"## Base Model Top-15 Next-Token Predictions at Final Token ({trace['tokens'][-1]['token_str']!r})",
            "",
            "| Rank | Token | Prob | Logit |",
            "| ---: | --- | ---: | ---: |",
        ]
    )
    for pred in trace.get("final_top15_predictions", []):
        lines.append(
            f"| {pred['rank']} | `{_md_code_tok(pred['token_str'])}` | {pred['prob']:.4f} | {pred['logit']:.3f} |"
        )

    # Strongest Non-Sink DLA Boosters & Suppressors
    boosters = trace.get("top_dla_boosters") or []
    suppressors = trace.get("top_dla_suppressors") or []
    if boosters or suppressors:
        lines.extend(
            [
                "",
                "## Direct Logit Attribution (DLA) Highlights on Top-15 Predictions (Non-Sink Tokens)",
                "",
                "| Effect | Pos / Token | Axis ID | Act | Identity | Target Next Token | Direct ΔLogit |",
                "| --- | --- | --- | ---: | --- | --- | ---: |",
            ]
        )
        for b in boosters[:8]:
            lines.append(
                f"| Booster | `[{b['token_pos']}]{_md_code_tok(b['source_token'])}` | `{b['axis_id']}` "
                f"| {b.get('activation', 0.0):.2f} | {_escape_md(b['identity'], 42)} "
                f"| `{_md_code_tok(b['target_token'])}` | `{b['logit_delta']:+.3f}` |"
            )
        for s in suppressors[:8]:
            lines.append(
                f"| Suppressor | `[{s['token_pos']}]{_md_code_tok(s['source_token'])}` | `{s['axis_id']}` "
                f"| {s.get('activation', 0.0):.2f} | {_escape_md(s['identity'], 42)} "
                f"| `{_md_code_tok(s['target_token'])}` | `{s['logit_delta']:+.3f}` |"
            )

    # KV-cache ablation summary (non-sink)
    ablations = [a for a in (trace.get("kv_ablations") or []) if not a.get("is_attention_sink")]
    if ablations:
        lines.extend(
            [
                "",
                "## Single-Token Middle-Layer Ablation Check (Non-Sink Tokens)",
                "",
                "| Pos / Token | Axis ID | Act | Empirical Role | KL(base‖abl) | Δp(top1) | Biggest Drop (Top-15) | Biggest Rise (Top-15) |",
                "| --- | --- | ---: | --- | ---: | ---: | --- | --- |",
            ]
        )
        for ab in ablations:
            bd = ab["biggest_drop"]
            br = ab["biggest_rise"]
            lines.append(
                f"| `[{ab['token_pos']}]{_md_code_tok(ab['token_str'])}` | `{ab['axis_id']}` | {ab['activation']:.2f} "
                f"| `{ab['empirical_role']}` | {ab['kl_divergence']:.5f} | {ab['top1_prob_delta']:+.4f} "
                f"| `{_md_code_tok(bd['token_str'])}` ({bd['prob_delta']:+.4f}) "
                f"| `{_md_code_tok(br['token_str'])}` ({br['prob_delta']:+.4f}) |"
            )

    # Unlabeled high-firing axes callout (non-sink)
    unlabeled_ids = trace.get("high_firing_unlabeled_axis_ids") or []
    if unlabeled_ids:
        lines.extend(
            [
                "",
                "## High-Firing Unlabeled (`flagged_unnameable`) Axes on This Prompt (Non-Sink Tokens)",
                "",
                "Run Part 1 (`axis_scout functional-label`) on these axes to interpret them as state transitions:",
                f"`{','.join(unlabeled_ids[:15])}`",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def trace_prompt(
    cfg: ScoutConfig,
    prompt: str = DEFAULT_TRACE_PROMPT,
    top_k: int = 5,
    ablate_top_k: int = 3,
    extra_layers: Sequence[int] | None = None,
    include_extra_checkpoints: bool = True,
    prepend_bos: bool = False,
    prepend_newline: bool = False,
    include_sink_ablations: bool = False,
    trace_out: str | Path | None = None,
    model: Any | None = None,
    tokenizer: Any | None = None,
    device: Any | None = None,
    projector: AxisProjector | None = None,
    registry: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Part 2 per-token prefill trace, DLA, and KV-cache ablation check."""
    import torch

    out_dir = cfg.out_path
    projector = projector or AxisProjector.from_out_dir(out_dir)
    registry = registry if registry is not None else load_axis_registry(out_dir)
    known_axes, unlabeled_axes = _select_known_axes(registry)

    model_name, target_layer = resolve_run_model_and_layer(cfg)
    if model is None or tokenizer is None or device is None:
        logger.info("Loading unquantized base model '%s'...", model_name)
        model, tokenizer, device = load_base_model_and_tokenizer(
            model_name,
            device_pref=cfg.device,
            dtype_pref=cfg.dtype,
        )

    n_layers = resolve_num_layers(model.config)
    if extra_layers is not None:
        checkpoint_layers = sorted(set([target_layer] + [int(l) for l in extra_layers if 0 <= int(l) < n_layers]))
    elif include_extra_checkpoints:
        early_l = max(0, n_layers // 4)
        late_l = min(n_layers - 1, (3 * n_layers) // 4)
        checkpoint_layers = sorted(set([early_l, target_layer, late_l]))
    else:
        checkpoint_layers = [target_layer]

    # Raw base-model tokenization (no chat/instruct tokens), with optional dummy prefix.
    token_ids, token_strs, n_prefix_tokens, prefix_desc = _tokenize_with_optional_prefix(
        tokenizer=tokenizer,
        prompt=prompt,
        prepend_bos=prepend_bos,
        prepend_newline=prepend_newline,
    )
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    seq_len = len(token_ids)

    captured, final_resid, base_final_logits = _run_prefill_capture(
        model=model,
        input_ids=input_ids,
        layers_to_capture=checkpoint_layers,
    )

    # Compute top-15 base predictions at the final token.
    base_logits_64 = base_final_logits.astype(np.float64)
    shifted = base_logits_64 - np.max(base_logits_64)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    top15_idx = np.argsort(-base_logits_64)[:15]
    top15_ids = [int(i) for i in top15_idx]
    final_top15_preds = [
        {
            "rank": rank,
            "token_id": tid,
            "token_str": tokenizer.decode([tid], skip_special_tokens=False),
            "prob": round(float(probs[tid]), 6),
            "logit": round(float(base_final_logits[tid]), 4),
        }
        for rank, tid in enumerate(top15_ids, start=1)
    ]

    # Encode middle-layer activations via trained SAE/SVD; project early/late via directions.
    mid_hidden = captured[target_layer]  # [T, D]
    token_l2_norms = np.linalg.norm(mid_hidden, axis=-1)  # [T]
    non_zero_norms = token_l2_norms[1:] if seq_len > 1 else token_l2_norms
    median_norm = float(np.median(non_zero_norms)) if non_zero_norms.size else 1.0

    mid_activations = projector.encode_residuals(mid_hidden, use_sae_encoder=True)  # [T, M]
    checkpoint_activations: dict[int, np.ndarray] = {target_layer: mid_activations}
    for lidx in checkpoint_layers:
        if lidx != target_layer:
            checkpoint_activations[lidx] = projector.encode_residuals(captured[lidx], use_sae_encoder=False)

    known_indices = [m["feature_index"] for m in known_axes]
    unlabeled_indices = [m["feature_index"] for m in unlabeled_axes]

    # Per-token top-K known axes (and top-3 unlabeled flagged axes for follow-up Part 1 labeling).
    tokens_report: list[dict[str, Any]] = []
    high_firing_unlabeled_set: list[tuple[float, str]] = []

    for pos in range(seq_len):
        mid_row = mid_activations[pos]
        l2_norm = float(token_l2_norms[pos])
        is_sink = bool(seq_len > 1 and l2_norm > 5.0 * max(median_norm, 1e-6))

        # Known/labeled axes ranked by positive activation at target middle layer.
        known_scored: list[dict[str, Any]] = []
        for meta in known_axes:
            fidx = meta["feature_index"]
            act = float(mid_row[fidx])
            if act > 0.0:
                entry = {
                    "axis_id": meta["axis_id"],
                    "feature_index": fidx,
                    "activation": round(act, 4),
                    "source": meta["source"],
                    "identity": meta["identity"],
                    "pre_state": meta["pre_state"],
                    "transition_effect": meta["transition_effect"],
                    "role_estimate": meta["role_estimate"],
                    "confidence": meta["confidence"],
                }
                known_scored.append(entry)
        known_scored.sort(key=lambda x: (-x["activation"], x["axis_id"]))
        top_known = known_scored[:top_k]

        # Track early/late checkpoint dot-product projections for those same top-K known axes.
        checkpoint_traces: dict[str, list[dict[str, Any]]] = {}
        for lidx in checkpoint_layers:
            if lidx == target_layer:
                continue
            row_l = checkpoint_activations[lidx][pos]
            l_scored = []
            for meta in known_axes:
                fidx = meta["feature_index"]
                val = float(row_l[fidx])
                if val > 0.0:
                    l_scored.append(
                        {
                            "axis_id": meta["axis_id"],
                            "projection": round(val, 4),
                            "identity": meta["identity"],
                        }
                    )
            l_scored.sort(key=lambda x: -x["projection"])
            checkpoint_traces[f"layer_{lidx}"] = l_scored[:3]

        # Also note top-3 unlabeled flagged axes firing here so user can prioritize Part 1.
        top_unlabeled: list[dict[str, Any]] = []
        if unlabeled_indices:
            u_scored = [
                (float(mid_row[u["feature_index"]]), u)
                for u in unlabeled_axes
                if float(mid_row[u["feature_index"]]) > 0.0
            ]
            u_scored.sort(key=lambda pair: -pair[0])
            for act, u in u_scored[:3]:
                top_unlabeled.append(
                    {
                        "axis_id": u["axis_id"],
                        "feature_index": u["feature_index"],
                        "activation": round(act, 4),
                        "attempted_label": u["static_label"],
                    }
                )
                if not is_sink:
                    high_firing_unlabeled_set.append((act, u["axis_id"]))

        tokens_report.append(
            {
                "pos": pos,
                "token_id": token_ids[pos],
                "token_str": token_strs[pos],
                "is_prefix_token": bool(pos < n_prefix_tokens),
                "residual_l2_norm": round(l2_norm, 3),
                "is_attention_sink": is_sink,
                "n_active_known_axes": len(known_scored),
                "top_known_axes": top_known,
                "checkpoint_layers": checkpoint_traces,
                "top_unlabeled_axes": top_unlabeled,
            }
        )

    # --- Direct Logit Attribution (DLA) at the final token position ---
    final_norm = find_final_norm(model)
    w_u = get_unembedding_weight(model)  # [V, D] float32 CPU
    rms_denom = compute_final_norm_scale(torch.as_tensor(final_resid, dtype=torch.float32), final_norm)
    w_u_top15 = w_u[top15_ids]  # [15, D]

    dla_contributions: list[dict[str, Any]] = []
    all_boosters: list[dict[str, Any]] = []
    all_suppressors: list[dict[str, Any]] = []
    final_boosters: list[dict[str, Any]] = []
    final_suppressors: list[dict[str, Any]] = []

    with torch.no_grad():
        for tok_info in tokens_report:
            pos = int(tok_info["pos"])
            tok_is_sink = bool(tok_info.get("is_attention_sink", False))
            src_tok = tok_info["token_str"]
            # Evaluate DLA for every top-K firing known axis at every token, plus ALL active known axes at final token.
            axes_for_dla = tok_info["top_known_axes"]
            if pos == seq_len - 1:
                # Include all active known axes at the final token so no major direct booster/suppressor is missed.
                final_active: list[dict[str, Any]] = []
                for meta in known_axes:
                    act = float(mid_activations[pos, meta["feature_index"]])
                    if act > 0.0:
                        final_active.append(
                            {
                                "axis_id": meta["axis_id"],
                                "feature_index": meta["feature_index"],
                                "activation": round(act, 4),
                                "identity": meta["identity"],
                                "role_estimate": meta["role_estimate"],
                            }
                        )
                axes_for_dla = final_active

            if not axes_for_dla:
                continue

            deltas = np.stack(
                [projector.residual_contribution(ax["feature_index"], ax["activation"]) for ax in axes_for_dla],
                axis=0,
            )  # [K, D]
            normed_deltas = apply_norm_weight_linearized(
                torch.as_tensor(deltas, dtype=torch.float32),
                final_norm,
                rms_denom=rms_denom,
            )  # [K, D]
            top15_logit_contribs = (normed_deltas @ w_u_top15.T).numpy()  # [K, 15]

            for row_i, ax in enumerate(axes_for_dla):
                contribs = top15_logit_contribs[row_i]
                paired = [
                    {
                        "token_id": int(top15_ids[j]),
                        "token_str": final_top15_preds[j]["token_str"],
                        "logit_delta": round(float(contribs[j]), 4),
                    }
                    for j in range(len(top15_ids))
                ]
                boosted = sorted([p for p in paired if p["logit_delta"] > 0], key=lambda x: -x["logit_delta"])[:3]
                suppressed = sorted([p for p in paired if p["logit_delta"] < 0], key=lambda x: x["logit_delta"])[:3]

                dla_entry = {
                    "token_pos": pos,
                    "source_token": src_tok,
                    "is_attention_sink": tok_is_sink,
                    "axis_id": ax["axis_id"],
                    "feature_index": ax["feature_index"],
                    "activation": ax["activation"],
                    "identity": ax["identity"],
                    "is_final_token": (pos == seq_len - 1),
                    "top1_logit_delta": round(float(contribs[0]), 4),
                    "max_abs_top15_delta": round(float(np.max(np.abs(contribs))), 4),
                    "top_boosted": boosted,
                    "top_suppressed": suppressed,
                }
                dla_contributions.append(dla_entry)

                # Exclude attention-sink positions from summary booster/suppressor rankings.
                if tok_is_sink:
                    continue

                if boosted:
                    b_item = {
                        "token_pos": pos,
                        "source_token": src_tok,
                        "axis_id": ax["axis_id"],
                        "activation": ax["activation"],
                        "identity": ax["identity"],
                        "target_token": boosted[0]["token_str"],
                        "logit_delta": boosted[0]["logit_delta"],
                    }
                    all_boosters.append(b_item)
                    if pos == seq_len - 1:
                        final_boosters.append(b_item)
                if suppressed:
                    s_item = {
                        "token_pos": pos,
                        "source_token": src_tok,
                        "axis_id": ax["axis_id"],
                        "activation": ax["activation"],
                        "identity": ax["identity"],
                        "target_token": suppressed[0]["token_str"],
                        "logit_delta": suppressed[0]["logit_delta"],
                    }
                    all_suppressors.append(s_item)
                    if pos == seq_len - 1:
                        final_suppressors.append(s_item)

    all_boosters.sort(key=lambda x: -x["logit_delta"])
    all_suppressors.sort(key=lambda x: x["logit_delta"])
    final_boosters.sort(key=lambda x: -x["logit_delta"])
    final_suppressors.sort(key=lambda x: x["logit_delta"])

    # --- KV-cache / indirect ablation check on non-sink tokens (+ final token control) ---
    kv_ablations: list[dict[str, Any]] = []
    if ablate_top_k > 0:
        for tok_info in tokens_report:
            pos = int(tok_info["pos"])
            tok_is_sink = bool(tok_info.get("is_attention_sink", False))
            if tok_is_sink and not include_sink_ablations:
                continue
            is_final = pos == seq_len - 1
            for ax in tok_info["top_known_axes"][:ablate_top_k]:
                delta_vec = projector.residual_contribution(ax["feature_index"], ax["activation"])
                abl_logits = _run_single_axis_ablation(
                    model=model,
                    input_ids=input_ids,
                    target_layer=target_layer,
                    token_pos=pos,
                    delta_vec=delta_vec,
                    device=device,
                )
                metrics = _compute_kl_and_deltas(
                    base_logits=base_final_logits,
                    ablated_logits=abl_logits,
                    top15_ids=top15_ids,
                    tokenizer=tokenizer,
                )
                kl = metrics["kl_divergence"]
                max_drop = abs(metrics["biggest_drop"]["prob_delta"])
                if is_final:
                    emp_role = "direct_logit_writer" if (kl >= 1e-4 or max_drop >= 0.005) else "low_direct_impact"
                else:
                    emp_role = (
                        "indirect_kv_state_writer"
                        if (kl >= 1e-4 or max_drop >= 0.005)
                        else "weak_kv_effect"
                    )

                kv_ablations.append(
                    {
                        "token_pos": pos,
                        "token_str": tok_info["token_str"],
                        "is_attention_sink": tok_is_sink,
                        "is_final_token": is_final,
                        "axis_id": ax["axis_id"],
                        "feature_index": ax["feature_index"],
                        "activation": ax["activation"],
                        "identity": ax["identity"],
                        "role_estimate": ax["role_estimate"],
                        "empirical_role": emp_role,
                        **metrics,
                    }
                )

    # Deduplicate high-firing unlabeled axes by max activation across non-sink tokens.
    high_firing_unlabeled_set.sort(key=lambda p: -p[0])
    seen_u: set[str] = set()
    high_firing_unlabeled_ids: list[str] = []
    for _, uid in high_firing_unlabeled_set:
        if uid not in seen_u:
            seen_u.add(uid)
            high_firing_unlabeled_ids.append(uid)

    n_verified = sum(1 for m in known_axes if "verified" in m["source"])
    n_func = sum(1 for m in known_axes if "functional_pass" in m["source"])

    sink_positions = [int(t["pos"]) for t in tokens_report if t["is_attention_sink"]]
    sink_shifted_to_prefix: bool | None = None
    if n_prefix_tokens > 0:
        sink_shifted_to_prefix = bool(
            sink_positions and all(p < n_prefix_tokens for p in sink_positions)
        )

    trace_result: dict[str, Any] = {
        "created_at": utc_now_iso(),
        "prompt": prompt,
        "prefix_applied": prefix_desc,
        "n_prefix_tokens": n_prefix_tokens,
        "sink_positions": sink_positions,
        "sink_shifted_to_prefix": sink_shifted_to_prefix,
        "model": model_name,
        "method": projector.method,
        "target_layer": target_layer,
        "checkpoint_layers": checkpoint_layers,
        "n_known_axes": len(known_axes),
        "n_verified_axes": n_verified,
        "n_functional_axes": n_func,
        "final_norm_rms_scale": round(float(rms_denom), 6),
        "tokens": tokens_report,
        "final_top15_predictions": final_top15_preds,
        "dla_contributions": dla_contributions,
        "top_dla_boosters": all_boosters[:15],
        "top_dla_suppressors": all_suppressors[:15],
        "final_token_dla_boosters": final_boosters[:15],
        "final_token_dla_suppressors": final_suppressors[:15],
        "kv_ablations": kv_ablations,
        "high_firing_unlabeled_axis_ids": high_firing_unlabeled_ids,
    }

    if trace_out is None:
        traces_dir = ensure_dir(out_dir / "traces")
        out_json = traces_dir / f"trace_{_slugify_prompt(prompt)}.json"
    else:
        out_json = Path(trace_out)
        ensure_dir(out_json.parent)

    write_json_atomic(out_json, trace_result)
    md_text = render_trace_markdown(trace_result)
    out_md = out_json.with_suffix(".md")
    out_md.write_text(md_text, encoding="utf-8")

    trace_result["trace_json_path"] = str(out_json)
    trace_result["trace_md_path"] = str(out_md)
    trace_result["markdown"] = md_text
    return trace_result
