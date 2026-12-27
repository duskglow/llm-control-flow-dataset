"""Contrastive prompt diffing at the target middle layer with sink masking and KV ablations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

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
    _escape_md,
    _md_code_tok,
    _run_prefill_capture,
    _run_single_axis_ablation,
    _select_known_axes,
    _slugify_prompt,
    _tokenize_with_optional_prefix,
)

logger = logging.getLogger(__name__)

DEFAULT_CONTRAST_PAIRS: list[tuple[str, str, str]] = [
    (
        "question_mode",
        "Why is the sky blue?",
        "Why is the grass green?",
    ),
    (
        "answer_completion",
        "Why is the sky blue? The sky is blue because",
        "Why is the grass green? The grass is green because",
    ),
]


def _encode_single_prompt(
    model: Any,
    tokenizer: Any,
    device: Any,
    projector: AxisProjector,
    prompt: str,
    target_layer: int,
    prepend_bos: bool = False,
    prepend_newline: bool = False,
) -> dict[str, Any]:
    import torch

    token_ids, token_strs, n_prefix, prefix_desc = _tokenize_with_optional_prefix(
        tokenizer=tokenizer,
        prompt=prompt,
        prepend_bos=prepend_bos,
        prepend_newline=prepend_newline,
    )
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    seq_len = len(token_ids)

    captured, _final_resid, final_logits = _run_prefill_capture(
        model=model,
        input_ids=input_ids,
        layers_to_capture=[target_layer],
    )
    mid_hidden = captured[target_layer]  # [T, D]
    l2_norms = np.linalg.norm(mid_hidden, axis=-1)
    non_zero_norms = l2_norms[1:] if seq_len > 1 else l2_norms
    median_norm = float(np.median(non_zero_norms)) if non_zero_norms.size else 1.0
    is_sink = [bool(seq_len > 1 and float(l2_norms[i]) > 5.0 * max(median_norm, 1e-6)) for i in range(seq_len)]

    acts = projector.encode_residuals(mid_hidden, use_sae_encoder=True)  # [T, M]

    logits64 = final_logits.astype(np.float64)
    shifted = logits64 - np.max(logits64)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    top15_ids = [int(i) for i in np.argsort(-logits64)[:15]]
    top15_preds = [
        {
            "rank": r,
            "token_id": tid,
            "token_str": tokenizer.decode([tid], skip_special_tokens=False),
            "prob": round(float(probs[tid]), 6),
            "logit": round(float(final_logits[tid]), 4),
        }
        for r, tid in enumerate(top15_ids, start=1)
    ]

    sink_positions = [i for i, flag in enumerate(is_sink) if flag]
    sink_shifted_to_prefix: bool | None = None
    if n_prefix > 0:
        sink_shifted_to_prefix = bool(sink_positions and all(p < n_prefix for p in sink_positions))

    return {
        "prompt": prompt,
        "prefix_applied": prefix_desc,
        "n_prefix_tokens": n_prefix,
        "sink_positions": sink_positions,
        "sink_shifted_to_prefix": sink_shifted_to_prefix,
        "input_ids": input_ids,
        "token_ids": token_ids,
        "token_strs": token_strs,
        "l2_norms": [round(float(x), 3) for x in l2_norms],
        "is_sink": is_sink,
        "activations": acts,
        "final_logits": final_logits,
        "top15_ids": top15_ids,
        "top15_preds": top15_preds,
    }


def _compute_position_contrast(
    pos_a: int,
    pos_b: int,
    tok_a: str,
    tok_b: str,
    row_a: np.ndarray,
    row_b: np.ndarray,
    known_axes: Sequence[dict[str, Any]],
    top_k: int = 8,
) -> dict[str, Any]:
    """Compare known axis activations at one aligned non-sink token pair."""
    shared: list[dict[str, Any]] = []
    a_spec: list[dict[str, Any]] = []
    b_spec: list[dict[str, Any]] = []

    for meta in known_axes:
        fidx = meta["feature_index"]
        aa = float(row_a[fidx])
        ab = float(row_b[fidx])
        if aa <= 0.0 and ab <= 0.0:
            continue
        diff = aa - ab
        min_act = min(aa, ab)
        max_act = max(aa, ab)
        base = {
            "axis_id": meta["axis_id"],
            "feature_index": fidx,
            "pos_a": pos_a,
            "pos_b": pos_b,
            "token_a": tok_a,
            "token_b": tok_b,
            "act_a": round(aa, 4),
            "act_b": round(ab, 4),
            "diff": round(diff, 4),
            "abs_diff": round(abs(diff), 4),
            "min_act": round(min_act, 4),
            "identity": meta["identity"],
            "role_estimate": meta["role_estimate"],
            "transition_effect": meta["transition_effect"],
        }
        if min_act > 0.0 and abs(diff) <= 0.5 * max_act:
            shared_score = min_act - 0.5 * abs(diff)
            shared.append({**base, "shared_score": round(shared_score, 4)})
        if diff > 0.0:
            a_spec.append(base)
        elif diff < 0.0:
            b_spec.append(base)

    shared.sort(key=lambda r: (-r["shared_score"], r["axis_id"]))
    a_spec.sort(key=lambda r: (-r["diff"], r["axis_id"]))
    b_spec.sort(key=lambda r: (r["diff"], r["axis_id"]))

    return {
        "pos_a": pos_a,
        "pos_b": pos_b,
        "token_a": tok_a,
        "token_b": tok_b,
        "shared": shared[:top_k],
        "prompt_a_specific": a_spec[:top_k],
        "prompt_b_specific": b_spec[:top_k],
    }


def _dedup_best_by_axis(rows: Sequence[dict[str, Any]], key_fn, limit: int) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        aid = row["axis_id"]
        if aid not in best or key_fn(row) > key_fn(best[aid]):
            best[aid] = row
    out = list(best.values())
    out.sort(key=lambda r: (-key_fn(r), r["axis_id"]))
    return out[:limit]


def contrast_pair(
    name: str,
    prompt_a: str,
    prompt_b: str,
    model: Any,
    tokenizer: Any,
    device: Any,
    projector: AxisProjector,
    known_axes: Sequence[dict[str, Any]],
    unlabeled_axes: Sequence[dict[str, Any]],
    target_layer: int,
    top_k: int = 8,
    ablate_top_n: int = 3,
    prepend_bos: bool = False,
    prepend_newline: bool = False,
) -> dict[str, Any]:
    """Run full contrastive diff + non-sink KV ablation check on a single (Prompt A, Prompt B) pair."""
    enc_a = _encode_single_prompt(
        model, tokenizer, device, projector, prompt_a, target_layer,
        prepend_bos=prepend_bos, prepend_newline=prepend_newline,
    )
    enc_b = _encode_single_prompt(
        model, tokenizer, device, projector, prompt_b, target_layer,
        prepend_bos=prepend_bos, prepend_newline=prepend_newline,
    )

    len_a = len(enc_a["token_ids"])
    len_b = len(enc_b["token_ids"])
    aligned_len = min(len_a, len_b)

    # Collect aligned non-sink positions (strictly skipping any sink or dummy prefix token).
    aligned_pairs: list[tuple[int, int]] = []
    for i in range(aligned_len):
        if enc_a["is_sink"][i] or enc_b["is_sink"][i]:
            continue
        if i < enc_a["n_prefix_tokens"] or i < enc_b["n_prefix_tokens"]:
            continue
        aligned_pairs.append((i, i))

    # Ensure final token pair (-1, -1) is always included if non-sink.
    final_pair = (len_a - 1, len_b - 1)
    if (
        final_pair not in aligned_pairs
        and not enc_a["is_sink"][final_pair[0]]
        and not enc_b["is_sink"][final_pair[1]]
    ):
        aligned_pairs.append(final_pair)

    per_position: list[dict[str, Any]] = []
    all_shared_candidates: list[dict[str, Any]] = []
    all_a_spec_candidates: list[dict[str, Any]] = []
    all_b_spec_candidates: list[dict[str, Any]] = []
    all_unlabeled_diffs: list[dict[str, Any]] = []

    for pa, pb in aligned_pairs:
        row_a = enc_a["activations"][pa]
        row_b = enc_b["activations"][pb]
        ta = enc_a["token_strs"][pa]
        tb = enc_b["token_strs"][pb]

        pos_diff = _compute_position_contrast(pa, pb, ta, tb, row_a, row_b, known_axes, top_k=top_k)
        per_position.append(pos_diff)
        all_shared_candidates.extend(pos_diff["shared"])
        all_a_spec_candidates.extend(pos_diff["prompt_a_specific"])
        all_b_spec_candidates.extend(pos_diff["prompt_b_specific"])

        for umeta in unlabeled_axes:
            fidx = umeta["feature_index"]
            aa = float(row_a[fidx])
            ab = float(row_b[fidx])
            diff = aa - ab
            if abs(diff) <= 1e-6:
                continue
            all_unlabeled_diffs.append(
                {
                    "axis_id": umeta["axis_id"],
                    "feature_index": fidx,
                    "pos_a": pa,
                    "pos_b": pb,
                    "token_a": ta,
                    "token_b": tb,
                    "act_a": round(aa, 4),
                    "act_b": round(ab, 4),
                    "diff": round(diff, 4),
                    "abs_diff": round(abs(diff), 4),
                    "favors": "A" if diff > 0 else "B",
                    "attempted_label": umeta.get("static_label"),
                }
            )

    final_contrast = next(
        (p for p in per_position if p["pos_a"] == len_a - 1 and p["pos_b"] == len_b - 1),
        per_position[-1] if per_position else {"shared": [], "prompt_a_specific": [], "prompt_b_specific": []},
    )

    top_shared = _dedup_best_by_axis(all_shared_candidates, lambda r: r["shared_score"], limit=top_k)
    top_a_specific = _dedup_best_by_axis(all_a_spec_candidates, lambda r: r["diff"], limit=top_k)
    top_b_specific = _dedup_best_by_axis(all_b_spec_candidates, lambda r: -r["diff"], limit=top_k)
    top_unlabeled_diff = _dedup_best_by_axis(all_unlabeled_diffs, lambda r: r["abs_diff"], limit=10)

    # --- KV-ablation check on non-sink positions: top 3 differential + top 3 shared known axes ---
    diff_pool = _dedup_best_by_axis(
        all_a_spec_candidates + all_b_spec_candidates,
        lambda r: r["abs_diff"],
        limit=ablate_top_n,
    )
    shared_pool = top_shared[:ablate_top_n]

    def _ablate_on_prompt(enc: dict[str, Any], prompt_tag: str, pos: int, ax_row: dict[str, Any], group: str) -> dict[str, Any]:
        fidx = int(ax_row["feature_index"])
        act = float(enc["activations"][pos, fidx])
        delta_vec = projector.residual_contribution(fidx, act)
        abl_logits = _run_single_axis_ablation(
            model=model,
            input_ids=enc["input_ids"],
            target_layer=target_layer,
            token_pos=pos,
            delta_vec=delta_vec,
            device=device,
        )
        metrics = _compute_kl_and_deltas(
            base_logits=enc["final_logits"],
            ablated_logits=abl_logits,
            top15_ids=enc["top15_ids"],
            tokenizer=tokenizer,
        )
        return {
            "group": group,
            "ablated_prompt": prompt_tag,
            "axis_id": ax_row["axis_id"],
            "feature_index": fidx,
            "identity": ax_row["identity"],
            "role_estimate": ax_row["role_estimate"],
            "token_pos": pos,
            "token_str": enc["token_strs"][pos],
            "is_final_token": bool(pos == len(enc["token_ids"]) - 1),
            "activation": round(act, 4),
            "diff_a_minus_b": ax_row["diff"],
            **metrics,
        }

    ablation_results: list[dict[str, Any]] = []
    if ablate_top_n > 0:
        for ax_row in diff_pool:
            if ax_row["diff"] >= 0:
                ablation_results.append(_ablate_on_prompt(enc_a, "A", int(ax_row["pos_a"]), ax_row, "differential"))
            else:
                ablation_results.append(_ablate_on_prompt(enc_b, "B", int(ax_row["pos_b"]), ax_row, "differential"))

        for ax_row in shared_pool:
            ablation_results.append(_ablate_on_prompt(enc_a, "A", int(ax_row["pos_a"]), ax_row, "shared"))
            ablation_results.append(_ablate_on_prompt(enc_b, "B", int(ax_row["pos_b"]), ax_row, "shared"))

    return {
        "pair_name": name,
        "prompt_a": prompt_a,
        "prompt_b": prompt_b,
        "tokens_a": [
            {
                "pos": i,
                "token_id": enc_a["token_ids"][i],
                "token_str": enc_a["token_strs"][i],
                "residual_l2_norm": enc_a["l2_norms"][i],
                "is_attention_sink": enc_a["is_sink"][i],
            }
            for i in range(len_a)
        ],
        "tokens_b": [
            {
                "pos": i,
                "token_id": enc_b["token_ids"][i],
                "token_str": enc_b["token_strs"][i],
                "residual_l2_norm": enc_b["l2_norms"][i],
                "is_attention_sink": enc_b["is_sink"][i],
            }
            for i in range(len_b)
        ],
        "prefix_applied": enc_a["prefix_applied"],
        "sink_positions_a": enc_a["sink_positions"],
        "sink_positions_b": enc_b["sink_positions"],
        "sink_shifted_to_prefix_a": enc_a["sink_shifted_to_prefix"],
        "sink_shifted_to_prefix_b": enc_b["sink_shifted_to_prefix"],
        "final_top15_a": enc_a["top15_preds"],
        "final_top15_b": enc_b["top15_preds"],
        "final_token_contrast": final_contrast,
        "top_shared_known": top_shared,
        "top_prompt_a_specific_known": top_a_specific,
        "top_prompt_b_specific_known": top_b_specific,
        "top_unlabeled_differential": top_unlabeled_diff,
        "per_position_contrast": per_position,
        "kv_ablations": ablation_results,
    }


def render_contrast_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary for one or more contrastive prompt pairs."""
    lines: list[str] = [
        "# Contrastive Prefill Axis Diff",
        "",
        f"- **Base Model:** `{report['model']}` (raw prefill) | **Target Layer:** `{report['target_layer']}`",
        f"- **Known Axes Projected:** `{report['n_known_axes']}` "
        f"(verified=`{report['n_verified_axes']}`, functional_pass=`{report['n_functional_axes']}`) | "
        f"**Unlabeled Pool:** `{report['n_unlabeled_axes']}`",
        "- **Attention-Sink Mask:** All `is_attention_sink` positions excluded from shared, differential, unlabeled, and KV-ablation rankings.",
    ]
    if report.get("prefix_applied"):
        lines.append(f"- **Prefix Prepended:** `{report['prefix_applied']}`")

    for pair in report["pairs"]:
        lines.extend(
            [
                "",
                f"## Pair: `{pair['pair_name']}`",
                "",
                f"- **Prompt A:** `{pair['prompt_a']}` (masked sink pos: `{pair['sink_positions_a']}`)",
                f"- **Prompt B:** `{pair['prompt_b']}` (masked sink pos: `{pair['sink_positions_b']}`)",
                "",
                "### Final-Token Top-15 Next-Token Predictions",
                "",
                "| Rank | Prompt A Token | Prob A | Logit A | Prompt B Token | Prob B | Logit B |",
                "| ---: | --- | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        preds_a = pair["final_top15_a"]
        preds_b = pair["final_top15_b"]
        for i in range(max(len(preds_a), len(preds_b))):
            pa = preds_a[i] if i < len(preds_a) else {"token_str": "", "prob": 0.0, "logit": 0.0}
            pb = preds_b[i] if i < len(preds_b) else {"token_str": "", "prob": 0.0, "logit": 0.0}
            lines.append(
                f"| {i + 1} | `{_md_code_tok(pa['token_str'])}` | {pa['prob']:.4f} | {pa['logit']:.2f} "
                f"| `{_md_code_tok(pb['token_str'])}` | {pb['prob']:.4f} | {pb['logit']:.2f} |"
            )

        # Shared vs Prompt-A-Specific vs Prompt-B-Specific Known Axes
        lines.extend(
            [
                "",
                "### Shared Causal-Framing Known Axes (Non-Sink Positions)",
                "",
                "| Axis ID | Pos (`A` / `B`) | Act A | Act B | A - B | Role | Identity |",
                "| --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for r in pair["top_shared_known"][:6]:
            lines.append(
                f"| `{r['axis_id']}` | `[{r['pos_a']}]{_md_code_tok(r['token_a'])}` / `{_md_code_tok(r['token_b'])}` "
                f"| {r['act_a']:.2f} | {r['act_b']:.2f} | `{r['diff']:+.2f}` | `{r['role_estimate']}` "
                f"| {_escape_md(r['identity'], 50)} |"
            )

        lines.extend(
            [
                "",
                "### Differential Known Axes: Prompt-A-Specific vs Prompt-B-Specific (Non-Sink)",
                "",
                "| Favors | Axis ID | Pos (`A` vs `B`) | Act A | Act B | A - B | Role | Identity |",
                "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for r in pair["top_prompt_a_specific_known"][:5]:
            lines.append(
                f"| **A** | `{r['axis_id']}` | `[{r['pos_a']}]{_md_code_tok(r['token_a'])}` vs `{_md_code_tok(r['token_b'])}` "
                f"| {r['act_a']:.2f} | {r['act_b']:.2f} | `{r['diff']:+.2f}` | `{r['role_estimate']}` "
                f"| {_escape_md(r['identity'], 46)} |"
            )
        for r in pair["top_prompt_b_specific_known"][:5]:
            lines.append(
                f"| **B** | `{r['axis_id']}` | `[{r['pos_a']}]{_md_code_tok(r['token_a'])}` vs `{_md_code_tok(r['token_b'])}` "
                f"| {r['act_a']:.2f} | {r['act_b']:.2f} | `{r['diff']:+.2f}` | `{r['role_estimate']}` "
                f"| {_escape_md(r['identity'], 46)} |"
            )

        # Final-token specifically
        fc = pair["final_token_contrast"]
        if fc.get("shared") or fc.get("prompt_a_specific") or fc.get("prompt_b_specific"):
            lines.extend(
                [
                    "",
                    f"### Final-Token Only (`{_md_code_tok(fc.get('token_a', ''))}`): Top Shared & Differential",
                    "",
                ]
            )
            sh_str = ", ".join(
                f"`{r['axis_id']}` ({r['act_a']:.2f}/{r['act_b']:.2f}: {_escape_md(r['identity'], 30)})"
                for r in fc.get("shared", [])[:3]
            )
            a_str = ", ".join(
                f"`{r['axis_id']}` ({r['diff']:+.2f}: {_escape_md(r['identity'], 30)})"
                for r in fc.get("prompt_a_specific", [])[:3]
            )
            b_str = ", ".join(
                f"`{r['axis_id']}` ({r['diff']:+.2f}: {_escape_md(r['identity'], 30)})"
                for r in fc.get("prompt_b_specific", [])[:3]
            )
            lines.append(f"- **Shared:** {sh_str or '_(none)_'}")
            lines.append(f"- **A-specific:** {a_str or '_(none)_'}")
            lines.append(f"- **B-specific:** {b_str or '_(none)_'}")

        # Top 10 Unlabeled Differential Axes
        lines.extend(
            [
                "",
                "### Top 10 Unlabeled Differential Axes (Candidates for `functional-label`)",
                "",
                "| Favors | Axis ID | Pos (`A` vs `B`) | Act A | Act B | A - B | Static Attempt |",
                "| --- | --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for r in pair["top_unlabeled_differential"]:
            lines.append(
                f"| **{r['favors']}** | `{r['axis_id']}` "
                f"| `[{r['pos_a']}]{_md_code_tok(r['token_a'])}` vs `{_md_code_tok(r['token_b'])}` "
                f"| {r['act_a']:.2f} | {r['act_b']:.2f} | `{r['diff']:+.2f}` "
                f"| {_escape_md(r.get('attempted_label') or 'UNNAMEABLE', 42)} |"
            )

        u_ids = [r["axis_id"] for r in pair["top_unlabeled_differential"]]
        if u_ids:
            lines.append(f"\n`--axis-ids {','.join(u_ids)}`")

        # KV Ablation Check
        if pair["kv_ablations"]:
            lines.extend(
                [
                    "",
                    "### KV-Ablation Check at Layer 12 (Top 3 Differential & Top 3 Shared, Non-Sink)",
                    "",
                    "| Group | Prompt | Pos / Token | Axis ID | Act | KL(base‖abl) | Δp(top1) | Biggest Drop (Top-15) | Biggest Rise (Top-15) |",
                    "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for ab in pair["kv_ablations"]:
                bd = ab["biggest_drop"]
                br = ab["biggest_rise"]
                lines.append(
                    f"| `{ab['group']}` | **{ab['ablated_prompt']}** | `[{ab['token_pos']}]{_md_code_tok(ab['token_str'])}` "
                    f"| `{ab['axis_id']}` | {ab['activation']:.2f} | {ab['kl_divergence']:.5f} "
                    f"| {ab['top1_prob_delta']:+.4f} "
                    f"| `{_md_code_tok(bd['token_str'])}` ({bd['prob_delta']:+.4f}) "
                    f"| `{_md_code_tok(br['token_str'])}` ({br['prob_delta']:+.4f}) |"
                )

    return "\n".join(lines).rstrip() + "\n"


def contrast_prompts(
    cfg: ScoutConfig,
    pairs: Sequence[tuple[str, str, str]] | None = None,
    top_k: int = 8,
    ablate_top_n: int = 3,
    prepend_bos: bool = False,
    prepend_newline: bool = False,
    contrast_out: str | Path | None = None,
    model: Any | None = None,
    tokenizer: Any | None = None,
    device: Any | None = None,
) -> dict[str, Any]:
    """Run contrastive diffing across one or more (name, prompt_a, prompt_b) pairs."""
    out_dir = cfg.out_path
    projector = AxisProjector.from_out_dir(out_dir)
    registry = load_axis_registry(out_dir)
    known_axes, unlabeled_axes = _select_known_axes(registry)

    model_name, target_layer = resolve_run_model_and_layer(cfg)
    if model is None or tokenizer is None or device is None:
        logger.info("Loading unquantized base model '%s'...", model_name)
        model, tokenizer, device = load_base_model_and_tokenizer(
            model_name,
            device_pref=cfg.device,
            dtype_pref=cfg.dtype,
        )

    target_pairs = list(pairs) if pairs is not None else list(DEFAULT_CONTRAST_PAIRS)
    pair_results = [
        contrast_pair(
            name=name,
            prompt_a=pa,
            prompt_b=pb,
            model=model,
            tokenizer=tokenizer,
            device=device,
            projector=projector,
            known_axes=known_axes,
            unlabeled_axes=unlabeled_axes,
            target_layer=target_layer,
            top_k=top_k,
            ablate_top_n=ablate_top_n,
            prepend_bos=prepend_bos,
            prepend_newline=prepend_newline,
        )
        for name, pa, pb in target_pairs
    ]

    n_verified = sum(1 for m in known_axes if "verified" in m["source"])
    n_func = sum(1 for m in known_axes if "functional_pass" in m["source"])
    prefix_desc = pair_results[0]["prefix_applied"] if pair_results else None

    report: dict[str, Any] = {
        "created_at": utc_now_iso(),
        "model": model_name,
        "method": projector.method,
        "target_layer": target_layer,
        "prefix_applied": prefix_desc,
        "n_known_axes": len(known_axes),
        "n_verified_axes": n_verified,
        "n_functional_axes": n_func,
        "n_unlabeled_axes": len(unlabeled_axes),
        "pairs": pair_results,
    }

    if contrast_out is None:
        traces_dir = ensure_dir(out_dir / "traces")
        slug = (
            "sky_vs_grass_default"
            if pairs is None
            else _slugify_prompt(f"{target_pairs[0][1]}_vs_{target_pairs[0][2]}")
        )
        out_json = traces_dir / f"contrast_{slug}.json"
    else:
        out_json = Path(contrast_out)
        ensure_dir(out_json.parent)

    write_json_atomic(out_json, report)
    md_text = render_contrast_markdown(report)
    out_md = out_json.with_suffix(".md")
    out_md.write_text(md_text, encoding="utf-8")

    report["contrast_json_path"] = str(out_json)
    report["contrast_md_path"] = str(out_md)
    report["markdown"] = md_text
    return report
