"""Multi-axis simultaneous group ablation at the target middle layer (matched & cross-domain)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from axis_scout.collect import find_transformer_layers
from axis_scout.config import ScoutConfig
from axis_scout.io_utils import ensure_dir, utc_now_iso, write_json_atomic
from axis_scout.model_lens import (
    AxisProjector,
    load_axis_registry,
    load_base_model_and_tokenizer,
    resolve_run_model_and_layer,
)
from axis_scout.trace_prompt import (
    _compute_kl_and_deltas,
    _md_code_tok,
    _run_prefill_capture,
    _tokenize_with_optional_prefix,
)

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_A = "Why is the sky blue? The sky is blue because"
DEFAULT_PROMPT_B = "Why is the grass green? The grass is green because"
DEFAULT_POSITIONS = [4, 5, 8, 10]

DEFAULT_SKY_CLUSTER = [
    "sae_00748",
    "sae_02335",
    "sae_00814",
    "sae_01180",
    "sae_02154",
    "sae_02464",
    "sae_02130",
    "sae_03101",
]
DEFAULT_GRASS_CLUSTER = [
    "sae_02288",
    "sae_03171",
    "sae_00041",
    "sae_01833",
    "sae_01451",
    "sae_00089",
    "sae_00391",
    "sae_00361",
]

DEFAULT_HIGHLIGHT_TOKENS_A = [" of", " it", " sunlight", " light", " blue", " water", " air", " nitrogen"]
DEFAULT_HIGHLIGHT_TOKENS_B = [" it", " of", " plants", " chlor", " green", " sunlight", " carbon", " light"]


def _parse_feature_index(axis_id: str) -> int:
    return int(axis_id.strip().split("_")[-1])


def _run_multi_position_ablation(
    model: Any,
    input_ids: Any,
    target_layer: int,
    deltas_by_pos: dict[int, np.ndarray],
) -> np.ndarray:
    """Simultaneously subtract delta vectors at all specified positions in one forward pass."""
    import torch

    layers = find_transformer_layers(model)
    if layers is None:
        raise RuntimeError("Multi-position ablation requires hookable transformer layers.")

    tensors_by_pos = {
        int(pos): torch.as_tensor(vec, dtype=torch.float32)
        for pos, vec in deltas_by_pos.items()
        if float(np.linalg.norm(vec)) > 0.0
    }

    def _hook(_mod, _inp, output):
        if isinstance(output, tuple):
            h = output[0].clone()
            for p, dvec in tensors_by_pos.items():
                h[:, p, :] = h[:, p, :] - dvec.to(device=h.device, dtype=h.dtype)
            return (h,) + output[1:]
        h = output.clone()
        for p, dvec in tensors_by_pos.items():
            h[:, p, :] = h[:, p, :] - dvec.to(device=h.device, dtype=h.dtype)
        return h

    handle = layers[target_layer].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        return out.logits[0, -1].detach().to(device="cpu", dtype=torch.float32).numpy()
    finally:
        handle.remove()


def _track_specific_tokens(
    base_logits: np.ndarray,
    abl_logits: np.ndarray,
    token_strings: Sequence[str],
    tokenizer: Any,
) -> list[dict[str, Any]]:
    """Compute exact probability & logit deltas for a list of target token strings."""
    b = np.asarray(base_logits, dtype=np.float64)
    a = np.asarray(abl_logits, dtype=np.float64)
    p = np.exp(b - np.max(b))
    p /= np.sum(p)
    q = np.exp(a - np.max(a))
    q /= np.sum(q)

    rows: list[dict[str, Any]] = []
    for tstr in token_strings:
        ids = tokenizer.encode(tstr, add_special_tokens=False)
        if not ids:
            continue
        tid = int(ids[0])
        decoded = tokenizer.decode([tid], skip_special_tokens=False)
        rows.append(
            {
                "query": tstr,
                "token_id": tid,
                "token_str": decoded,
                "base_prob": round(float(p[tid]), 6),
                "ablated_prob": round(float(q[tid]), 6),
                "prob_delta": round(float(q[tid] - p[tid]), 6),
                "base_logit": round(float(b[tid]), 4),
                "ablated_logit": round(float(a[tid]), 4),
                "logit_delta": round(float(a[tid] - b[tid]), 4),
            }
        )
    return rows


def _mean_pairwise_cosine(projector: AxisProjector, axis_ids: Sequence[str]) -> float:
    idxs = [_parse_feature_index(a) for a in axis_ids]
    vecs = projector.directions[idxs].astype(np.float64)
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    unit = vecs / np.maximum(norms, 1e-12)
    sim = unit @ unit.T
    k = sim.shape[0]
    if k < 2:
        return 0.0
    tri = sim[np.triu_indices(k, k=1)]
    return round(float(np.mean(tri)), 4)


def _eval_cluster_on_prompt(
    prompt_label: str,
    cluster_label: str,
    axis_ids: Sequence[str],
    positions: Sequence[int],
    enc: dict[str, Any],
    highlight_tokens: Sequence[str],
    model: Any,
    tokenizer: Any,
    projector: AxisProjector,
    registry: dict[str, dict[str, Any]],
    target_layer: int,
) -> dict[str, Any]:
    """Run individual single-axis ablations AND simultaneous group ablation for one (cluster, prompt)."""
    acts = enc["activations"]  # [T, M]
    mid_hidden = enc["mid_hidden"]  # [T, D]
    seq_len = len(enc["token_ids"])
    valid_positions = [int(p) for p in positions if 0 <= int(p) < seq_len and not enc["is_sink"][int(p)]]

    # 1. Single-axis baselines (clamped across the same target positions)
    single_axis_results: list[dict[str, Any]] = []
    group_deltas_by_pos: dict[int, np.ndarray] = {
        p: np.zeros(projector.hidden_dim, dtype=np.float32) for p in valid_positions
    }

    for aid in axis_ids:
        fidx = _parse_feature_index(aid)
        reg = registry.get(aid) or {}
        fp = reg.get("functional_pass") or {}
        identity = fp.get("identity") or reg.get("label") or "UNNAMEABLE"
        role = fp.get("role_estimate") or reg.get("triage") or "unknown"

        pos_acts: dict[str, float] = {}
        single_deltas: dict[int, np.ndarray] = {}
        for p in valid_positions:
            act_val = float(acts[p, fidx])
            pos_acts[f"{p}:{enc['token_strs'][p]}"] = round(act_val, 4)
            if act_val > 0.0:
                dvec = projector.residual_contribution(fidx, act_val)
                single_deltas[p] = dvec
                group_deltas_by_pos[p] = group_deltas_by_pos[p] + dvec

        if single_deltas:
            abl_logits = _run_multi_position_ablation(
                model=model,
                input_ids=enc["input_ids"],
                target_layer=target_layer,
                deltas_by_pos=single_deltas,
            )
        else:
            abl_logits = enc["final_logits"]

        m = _compute_kl_and_deltas(
            base_logits=enc["final_logits"],
            ablated_logits=abl_logits,
            top15_ids=enc["top15_ids"],
            tokenizer=tokenizer,
        )
        single_axis_results.append(
            {
                "axis_id": aid,
                "feature_index": fidx,
                "identity": identity,
                "role": role,
                "activations_at_positions": pos_acts,
                "sum_activation": round(sum(pos_acts.values()), 4),
                "kl_divergence": m["kl_divergence"],
                "top1_prob_delta": m["top1_prob_delta"],
                "top1_logit_delta": m["top1_logit_delta"],
                "biggest_drop": m["biggest_drop"],
                "biggest_rise": m["biggest_rise"],
            }
        )

    # 2. Simultaneous group ablation across all axes in cluster at valid_positions
    group_abl_logits = _run_multi_position_ablation(
        model=model,
        input_ids=enc["input_ids"],
        target_layer=target_layer,
        deltas_by_pos=group_deltas_by_pos,
    )
    group_metrics = _compute_kl_and_deltas(
        base_logits=enc["final_logits"],
        ablated_logits=group_abl_logits,
        top15_ids=enc["top15_ids"],
        tokenizer=tokenizer,
    )
    domain_highlights = _track_specific_tokens(
        base_logits=enc["final_logits"],
        abl_logits=group_abl_logits,
        token_strings=highlight_tokens,
        tokenizer=tokenizer,
    )

    sum_single_kl = float(sum(r["kl_divergence"] for r in single_axis_results))
    max_single_kl = float(max((r["kl_divergence"] for r in single_axis_results), default=0.0))
    group_kl = float(group_metrics["kl_divergence"])
    super_additivity_ratio = (
        round(group_kl / sum_single_kl, 4) if sum_single_kl > 1e-12 else None
    )

    # Diagnostic: fraction of L2 norm removed at each clamped position
    norm_removal: dict[str, dict[str, float]] = {}
    for p in valid_positions:
        base_norm = float(np.linalg.norm(mid_hidden[p]))
        delta_norm = float(np.linalg.norm(group_deltas_by_pos[p]))
        norm_removal[f"{p}:{enc['token_strs'][p]}"] = {
            "base_l2": round(base_norm, 3),
            "delta_l2": round(delta_norm, 3),
            "delta_over_base_ratio": round(delta_norm / max(base_norm, 1e-6), 4),
        }

    return {
        "prompt_label": prompt_label,
        "cluster_label": cluster_label,
        "axis_ids": list(axis_ids),
        "clamped_positions": [
            {"pos": p, "token_str": enc["token_strs"][p]} for p in valid_positions
        ],
        "cluster_mean_pairwise_cosine": _mean_pairwise_cosine(projector, axis_ids),
        "norm_removal_by_position": norm_removal,
        "sum_single_axis_kl": round(sum_single_kl, 6),
        "max_single_axis_kl": round(max_single_kl, 6),
        "group_kl_divergence": round(group_kl, 6),
        "super_additivity_ratio": super_additivity_ratio,
        "is_super_additive": bool(super_additivity_ratio is not None and super_additivity_ratio > 1.0),
        "group_metrics": group_metrics,
        "domain_token_shifts": domain_highlights,
        "single_axis_baselines": single_axis_results,
    }


def render_group_ablation_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary of matched vs cross-domain group ablations."""
    lines: list[str] = [
        "# Layer-12 Group Ablation: Sky vs. Grass (`answer_completion`)",
        "",
        f"- **Model:** `{report['model']}` | **Layer:** `{report['target_layer']}` | **Prefix:** `{report['prefix_applied']}`",
        f"- **Prompt A:** `{report['prompt_a']}` (sink masked: `{report['sink_positions_a']}`)",
        f"- **Prompt B:** `{report['prompt_b']}` (sink masked: `{report['sink_positions_b']}`)",
        f"- **Clamped Positions:** `{report['positions']}`",
        "",
        "## 1. KL Divergence Summary & Super-Additivity Check",
        "",
        "| Condition | Cluster -> Prompt | Max Single KL | Sum Single KLs | Group KL | Group / Sum Ratio | Super-Additive? | Δp(top1) | Biggest Drop (Top-15) | Biggest Rise (Top-15) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |",
    ]

    order = [
        ("Matched A", "sky_on_A"),
        ("Cross A (ctrl)", "grass_on_A"),
        ("Matched B", "grass_on_B"),
        ("Cross B (ctrl)", "sky_on_B"),
    ]
    for label, key in order:
        ev = report["evaluations"][key]
        gm = ev["group_metrics"]
        ratio = f"{ev['super_additivity_ratio']:.2f}x" if ev["super_additivity_ratio"] is not None else "—"
        bd = gm["biggest_drop"]
        br = gm["biggest_rise"]
        lines.append(
            f"| **{label}** | `{ev['cluster_label']}` -> **{ev['prompt_label']}** "
            f"| {ev['max_single_axis_kl']:.6f} | {ev['sum_single_axis_kl']:.6f} "
            f"| **{ev['group_kl_divergence']:.6f}** | {ratio} | `{ev['is_super_additive']}` "
            f"| `{gm['top1_prob_delta']:+.4f}` (`{_md_code_tok(gm['top1_token_str'])}`) "
            f"| `{_md_code_tok(bd['token_str'])}` ({bd['prob_delta']:+.4f}) "
            f"| `{_md_code_tok(br['token_str'])}` ({br['prob_delta']:+.4f}) |"
        )

    # Specificity ratios
    kl_sky_a = report["evaluations"]["sky_on_A"]["group_kl_divergence"]
    kl_grass_a = report["evaluations"]["grass_on_A"]["group_kl_divergence"]
    kl_grass_b = report["evaluations"]["grass_on_B"]["group_kl_divergence"]
    kl_sky_b = report["evaluations"]["sky_on_B"]["group_kl_divergence"]
    spec_a = kl_sky_a / max(kl_grass_a, 1e-9)
    spec_b = kl_grass_b / max(kl_sky_b, 1e-9)
    lines.extend(
        [
            "",
            f"- **Domain Specificity (Matched / Cross KL):** Prompt A (`sky_on_A / grass_on_A`) = **{spec_a:.2f}x** | "
            f"Prompt B (`grass_on_B / sky_on_B`) = **{spec_b:.2f}x**",
        ]
    )

    # 2. Domain & top-token probability/logit deltas for Matched A and Matched B
    for title, matched_key, cross_key in (
        ("Prompt A (`...sky is blue because`): Sky Cluster vs. Grass Cross-Control", "sky_on_A", "grass_on_A"),
        ("Prompt B (`...grass is green because`): Grass Cluster vs. Sky Cross-Control", "grass_on_B", "sky_on_B"),
    ):
        ev_m = report["evaluations"][matched_key]
        ev_c = report["evaluations"][cross_key]
        cross_by_tok = {r["query"]: r for r in ev_c["domain_token_shifts"]}

        lines.extend(
            [
                "",
                f"## 2. Domain & Function Token Shifts — {title}",
                "",
                "| Token | Base Prob | Matched ΔProb | Matched ΔLogit | Cross-Ctrl ΔProb | Cross-Ctrl ΔLogit |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in ev_m["domain_token_shifts"]:
            cr = cross_by_tok.get(row["query"], {})
            lines.append(
                f"| `{_md_code_tok(row['token_str'])}` | {row['base_prob']:.4f} "
                f"| `{row['prob_delta']:+.5f}` | `{row['logit_delta']:+.3f}` "
                f"| `{cr.get('prob_delta', 0.0):+.5f}` | `{cr.get('logit_delta', 0.0):+.3f}` |"
            )

    # 3. Single-axis breakdown for matched runs
    lines.extend(
        [
            "",
            "## 3. Single-Axis Baselines Within Each Matched Cluster",
            "",
            "| Cluster | Axis ID | Sum Act (Pos 4,5,8,10) | Single KL | Δp(top1) | Identity |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for key in ("sky_on_A", "grass_on_B"):
        ev = report["evaluations"][key]
        for s in sorted(ev["single_axis_baselines"], key=lambda r: -r["kl_divergence"]):
            lines.append(
                f"| `{ev['cluster_label']}` | `{s['axis_id']}` | {s['sum_activation']:.2f} "
                f"| {s['kl_divergence']:.6f} | `{s['top1_prob_delta']:+.4f}` | {s['identity'][:55]} |"
            )

    return "\n".join(lines).rstrip() + "\n"


def run_group_ablation(
    cfg: ScoutConfig,
    prompt_a: str = DEFAULT_PROMPT_A,
    prompt_b: str = DEFAULT_PROMPT_B,
    sky_cluster: Sequence[str] = DEFAULT_SKY_CLUSTER,
    grass_cluster: Sequence[str] = DEFAULT_GRASS_CLUSTER,
    positions: Sequence[int] = DEFAULT_POSITIONS,
    prepend_newline: bool = True,
    prepend_bos: bool = False,
    out_json_path: str | Path | None = None,
    model: Any | None = None,
    tokenizer: Any | None = None,
    device: Any | None = None,
) -> dict[str, Any]:
    """Run matched and cross-domain simultaneous group ablations at layer 12."""
    import torch

    out_dir = cfg.out_path
    projector = AxisProjector.from_out_dir(out_dir)
    registry = load_axis_registry(out_dir)

    model_name, target_layer = resolve_run_model_and_layer(cfg)
    if model is None or tokenizer is None or device is None:
        logger.info("Loading unquantized base model '%s'...", model_name)
        model, tokenizer, device = load_base_model_and_tokenizer(
            model_name,
            device_pref=cfg.device,
            dtype_pref=cfg.dtype,
        )

    def _encode(prompt: str) -> dict[str, Any]:
        token_ids, token_strs, n_prefix, prefix_desc = _tokenize_with_optional_prefix(
            tokenizer=tokenizer,
            prompt=prompt,
            prepend_bos=prepend_bos,
            prepend_newline=prepend_newline,
        )
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        captured, _final_resid, final_logits = _run_prefill_capture(
            model=model,
            input_ids=input_ids,
            layers_to_capture=[target_layer],
        )
        mid_hidden = captured[target_layer]
        l2_norms = np.linalg.norm(mid_hidden, axis=-1)
        non_zero = l2_norms[1:] if len(token_ids) > 1 else l2_norms
        med = float(np.median(non_zero)) if non_zero.size else 1.0
        is_sink = [bool(len(token_ids) > 1 and float(l2_norms[i]) > 5.0 * max(med, 1e-6)) for i in range(len(token_ids))]
        acts = projector.encode_residuals(mid_hidden, use_sae_encoder=True)

        logits64 = final_logits.astype(np.float64)
        top15_ids = [int(i) for i in np.argsort(-logits64)[:15]]
        return {
            "prompt": prompt,
            "prefix_applied": prefix_desc,
            "n_prefix_tokens": n_prefix,
            "input_ids": input_ids,
            "token_ids": token_ids,
            "token_strs": token_strs,
            "l2_norms": [round(float(x), 3) for x in l2_norms],
            "is_sink": is_sink,
            "sink_positions": [i for i, fl in enumerate(is_sink) if fl],
            "mid_hidden": mid_hidden,
            "activations": acts,
            "final_logits": final_logits,
            "top15_ids": top15_ids,
        }

    enc_a = _encode(prompt_a)
    enc_b = _encode(prompt_b)

    evals = {
        "sky_on_A": _eval_cluster_on_prompt(
            "A", "sky_cluster", sky_cluster, positions, enc_a, DEFAULT_HIGHLIGHT_TOKENS_A,
            model, tokenizer, projector, registry, target_layer,
        ),
        "grass_on_A": _eval_cluster_on_prompt(
            "A", "grass_cluster", grass_cluster, positions, enc_a, DEFAULT_HIGHLIGHT_TOKENS_A,
            model, tokenizer, projector, registry, target_layer,
        ),
        "grass_on_B": _eval_cluster_on_prompt(
            "B", "grass_cluster", grass_cluster, positions, enc_b, DEFAULT_HIGHLIGHT_TOKENS_B,
            model, tokenizer, projector, registry, target_layer,
        ),
        "sky_on_B": _eval_cluster_on_prompt(
            "B", "sky_cluster", sky_cluster, positions, enc_b, DEFAULT_HIGHLIGHT_TOKENS_B,
            model, tokenizer, projector, registry, target_layer,
        ),
    }

    report: dict[str, Any] = {
        "created_at": utc_now_iso(),
        "model": model_name,
        "target_layer": target_layer,
        "prefix_applied": enc_a["prefix_applied"],
        "prompt_a": prompt_a,
        "prompt_b": prompt_b,
        "tokens_a": [
            {"pos": i, "token_str": enc_a["token_strs"][i], "l2": enc_a["l2_norms"][i], "is_sink": enc_a["is_sink"][i]}
            for i in range(len(enc_a["token_ids"]))
        ],
        "tokens_b": [
            {"pos": i, "token_str": enc_b["token_strs"][i], "l2": enc_b["l2_norms"][i], "is_sink": enc_b["is_sink"][i]}
            for i in range(len(enc_b["token_ids"]))
        ],
        "sink_positions_a": enc_a["sink_positions"],
        "sink_positions_b": enc_b["sink_positions"],
        "positions": [int(p) for p in positions],
        "sky_cluster": list(sky_cluster),
        "grass_cluster": list(grass_cluster),
        "evaluations": evals,
    }

    target_json = Path(out_json_path) if out_json_path is not None else (out_dir / "group_ablation_sky_vs_grass.json")
    ensure_dir(target_json.parent)
    write_json_atomic(target_json, report)

    md_text = render_group_ablation_markdown(report)
    target_md = target_json.with_suffix(".md")
    target_md.write_text(md_text, encoding="utf-8")

    report["out_json_path"] = str(target_json)
    report["out_md_path"] = str(target_md)
    report["markdown"] = md_text
    return report
