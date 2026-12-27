"""Stage 5: Triage axes into verified, flagged unnameable, structural noise, and summary.md."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from axis_scout.config import ScoutConfig
from axis_scout.io_utils import (
    ensure_dir,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_json_atomic,
    write_jsonl_atomic,
)

logger = logging.getLogger(__name__)


def _merge_top_bottom_examples(axis: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Combine Half A and Half B examples (tagged with their split) sorted by activation."""
    top_examples: list[dict[str, Any]] = []
    for ex in axis["half_a"].get("high") or []:
        top_examples.append({"split": "half_a", **ex})
    for ex in axis["half_b"].get("high") or []:
        top_examples.append({"split": "half_b", **ex})
    top_examples.sort(key=lambda e: -float(e.get("activation", 0.0)))

    bottom_examples: list[dict[str, Any]] = []
    for ex in axis["half_a"].get("low") or []:
        bottom_examples.append({"split": "half_a", **ex})
    for ex in axis["half_b"].get("low") or []:
        bottom_examples.append({"split": "half_b", **ex})
    bottom_examples.sort(key=lambda e: float(e.get("activation", 0.0)))

    return top_examples, bottom_examples


def _is_high_coherence(stats: dict[str, Any], cfg: ScoutConfig) -> bool:
    return (
        float(stats.get("coherence_score", 0.0)) >= cfg.min_coherence_score
        and float(stats.get("kurtosis", 0.0)) >= cfg.min_kurtosis
        and int(stats.get("unique_docs_top30", 0)) >= cfg.min_unique_docs_top30
    )


def _escape_md_cell(text: str, max_len: int = 90) -> str:
    flat = " ".join(str(text).split()).replace("|", "\\|")
    if len(flat) > max_len:
        flat = flat[: max_len - 3].rstrip() + "..."
    return flat


def _summarize_token_log(token_log_path: Path) -> dict[str, dict[str, int]]:
    rows = read_jsonl(token_log_path)
    by_stage: dict[str, dict[str, int]] = {}
    for row in rows:
        st = str(row.get("stage", "unknown"))
        bucket = by_stage.setdefault(
            st,
            {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )
        bucket["api_calls"] += 1
        bucket["prompt_tokens"] += int(row.get("prompt_tokens", 0))
        bucket["completion_tokens"] += int(row.get("completion_tokens", 0))
        bucket["total_tokens"] += int(row.get("total_tokens", 0))
    return by_stage


def _render_summary_markdown(
    cfg: ScoutConfig,
    stage1_manifest: dict[str, Any] | None,
    stage2_manifest: dict[str, Any],
    stage3_manifest: dict[str, Any] | None,
    stage4_manifest: dict[str, Any] | None,
    verified: list[dict[str, Any]],
    flagged_unnameable: list[dict[str, Any]],
    structural_noise: list[dict[str, Any]],
    low_coherence_unverified: list[dict[str, Any]],
    unevaluated_non_structural: int,
    token_totals: dict[str, dict[str, int]],
) -> str:
    lines: list[str] = [
        "# axis_scout Report",
        "",
        f"Generated: `{utc_now_iso()}`",
        "",
        "## Run Configuration",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Target Model | `{stage1_manifest.get('model', cfg.model) if stage1_manifest else cfg.model}` |",
        f"| Target Layer | `{stage1_manifest.get('target_layer', cfg.layer) if stage1_manifest else cfg.layer}` |",
        f"| Decomposition Method | `{stage2_manifest.get('method', cfg.method)}` |",
        f"| Samples x Hidden Dim | `{stage2_manifest.get('n_samples', '?')} x {stage2_manifest.get('hidden_dim', '?')}` |",
        f"| Local Labeling Model | `{cfg.api_model}` (`{cfg.api_base}`) |",
        f"| Verification Threshold | `balanced_accuracy >= {cfg.verify_threshold:.2f}` |",
        f"| High-Coherence Filter | `coherence >= {cfg.min_coherence_score:.2f}`, `kurtosis >= {cfg.min_kurtosis:.2f}`, `unique_docs_top30 >= {cfg.min_unique_docs_top30}` |",
    ]
    if cfg.max_axes is not None:
        lines.append(f"| Dry-Run Axis Cap (`--max-axes`) | `{cfg.max_axes}` |")

    lines.extend(
        [
            "",
            "## Pipeline Counts",
            "",
            "| Category | Count |",
            "| --- | ---: |",
            f"| Total Extracted Latents/Components | {stage2_manifest.get('n_total_extracted', 0)} |",
            f"| Dropped Dead Latents | {stage2_manifest.get('n_dead_dropped', 0)} |",
            f"| Dropped Saturated Latents | {stage2_manifest.get('n_saturated_dropped', 0)} |",
            f"| Structural Noise (`structural_noise.jsonl`) | {len(structural_noise)} |",
            f"| Non-Structural Candidate Axes | {stage2_manifest.get('n_non_structural_axes', 0)} |",
            f"| Labeled & Verified (`labeled_verified.jsonl`) | {len(verified)} |",
            f"| **Flagged High-Coherence Unnameable (`flagged_unnameable.jsonl`)** | **{len(flagged_unnameable)}** |",
            f"| Low-Coherence Unverified / Unnameable | {len(low_coherence_unverified)} |",
        ]
    )
    if unevaluated_non_structural > 0:
        lines.append(f"| Not Yet Sent to LLM (capped by `--max-axes`) | {unevaluated_non_structural} |")

    # Token usage section
    lines.extend(
        [
            "",
            "## Token Usage by Stage",
            "",
            "| Stage | Fresh API Calls | Cache Hits (last run) | Prompt Tokens | Completion Tokens | Total Tokens |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    stage_manifests = {
        "label": (stage3_manifest or {}).get("token_usage") or {},
        "verify": (stage4_manifest or {}).get("token_usage") or {},
    }
    grand_calls = grand_prompt = grand_comp = grand_total = 0
    for st in ("label", "verify"):
        logged = token_totals.get(st, {})
        last_run = stage_manifests.get(st, {})
        calls = int(logged.get("api_calls", last_run.get("api_calls", 0)))
        hits = int(last_run.get("cache_hits", 0))
        ptok = int(logged.get("prompt_tokens", last_run.get("prompt_tokens", 0)))
        ctok = int(logged.get("completion_tokens", last_run.get("completion_tokens", 0)))
        ttok = int(logged.get("total_tokens", last_run.get("total_tokens", 0)))
        grand_calls += calls
        grand_prompt += ptok
        grand_comp += ctok
        grand_total += ttok
        lines.append(f"| `{st}` | {calls} | {hits} | {ptok:,} | {ctok:,} | {ttok:,} |")
    lines.append(f"| **Total (cumulative API log)** | **{grand_calls}** | — | **{grand_prompt:,}** | **{grand_comp:,}** | **{grand_total:,}** |")

    # Top 15 Verified Axes
    lines.extend(
        [
            "",
            "## Top 15 Verified Axes",
            "",
        ]
    )
    if not verified:
        lines.append("_No axes passed Half B verification._")
    else:
        lines.extend(
            [
                "| Rank | Axis ID | Proposed Label | Category | Bal. Acc | F1 | Kappa | Kurtosis | Coherence |",
                "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rank, row in enumerate(verified[:15], start=1):
            m = row["verification_metrics"]
            s = row["stats"]
            lines.append(
                f"| {rank} | `{row['axis_id']}` | {_escape_md_cell(row['label'], 60)} "
                f"| `{row.get('category', '')}` | {m['balanced_accuracy']:.3f} | {m['f1']:.3f} "
                f"| {m['cohens_kappa']:.3f} | {s['kurtosis']:.2f} | {s['coherence_score']:.2f} |"
            )

    # Top 15 Flagged Unnameable Axes (sorted by coherence/kurtosis)
    lines.extend(
        [
            "",
            "## Top 15 Flagged High-Coherence Unnameable Axes",
            "",
            "Axes that passed structural-noise filtering and show strong cross-document activation coherence, "
            "yet the local LLM either answered `UNNAMEABLE` or failed blind Half B verification.",
            "",
        ]
    )
    if not flagged_unnameable:
        lines.append("_No high-coherence unnameable axes flagged under current thresholds._")
    else:
        lines.extend(
            [
                "| Rank | Axis ID | Reason | Attempted Label | Half B Bal. Acc | Coherence | Kurtosis | Top/Med | Unique Docs (Top-30) |",
                "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rank, row in enumerate(flagged_unnameable[:15], start=1):
            s = row["stats"]
            m = row.get("verification_metrics")
            acc_str = f"{m['balanced_accuracy']:.3f}" if m else "—"
            lines.append(
                f"| {rank} | `{row['axis_id']}` | `{row['flag_reason']}` "
                f"| {_escape_md_cell(row.get('attempted_label', 'UNNAMEABLE'), 45)} | {acc_str} "
                f"| {s['coherence_score']:.2f} | {s['kurtosis']:.2f} | {s['top_vs_median_ratio']:.2f} "
                f"| {s['unique_docs_top30']} |"
            )

        lines.extend(["", "### Inspection Previews (Top Flagged Unnameables)", ""])
        for rank, row in enumerate(flagged_unnameable[:10], start=1):
            s = row["stats"]
            lines.append(
                f"#### {rank}. `{row['axis_id']}` "
                f"(coherence={s['coherence_score']:.2f}, kurtosis={s['kurtosis']:.2f}, "
                f"unique_docs={s['unique_docs_top30']}, reason=`{row['flag_reason']}`)"
            )
            if row.get("attempted_label") and row["attempted_label"] != "UNNAMEABLE":
                lines.append(
                    f"- **Failed LLM hypothesis:** {row['attempted_label']} — _{row.get('attempted_description', '')}_"
                )
            for ex in (row.get("top_examples") or [])[:4]:
                snippet = " ".join(str(ex.get("marked_context", "")).split())
                if len(snippet) > 220:
                    snippet = snippet[:217] + "..."
                lines.append(f"- `act={ex['activation']:.3f}` (`{ex['doc_id']}`): {snippet}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_report(cfg: ScoutConfig) -> dict[str, Any]:
    """Execute Stage 5 (report): triage axes and write the 4 output artifacts into out_dir."""
    out_dir = ensure_dir(cfg.out_path)
    stage2_axes_path = cfg.stage2_dir / "axes.jsonl"
    stage2_manifest_path = cfg.stage2_dir / "manifest.json"
    if not stage2_axes_path.exists() or not stage2_manifest_path.exists():
        raise FileNotFoundError(
            f"Stage 2 output missing in {cfg.stage2_dir}. Run `axis_scout extract` first."
        )

    stage1_manifest = (
        read_json(cfg.stage1_dir / "manifest.json")
        if (cfg.stage1_dir / "manifest.json").exists()
        else None
    )
    stage2_manifest = read_json(stage2_manifest_path)
    stage3_manifest = (
        read_json(cfg.stage3_dir / "manifest.json")
        if (cfg.stage3_dir / "manifest.json").exists()
        else None
    )
    stage4_manifest = (
        read_json(cfg.stage4_dir / "manifest.json")
        if (cfg.stage4_dir / "manifest.json").exists()
        else None
    )

    axes = read_jsonl(stage2_axes_path)
    labels_by_id = {row["axis_id"]: row for row in read_jsonl(cfg.stage3_dir / "labels.jsonl")}
    verifs_by_id = {row["axis_id"]: row for row in read_jsonl(cfg.stage4_dir / "verifications.jsonl")}
    func_by_id = {
        row["axis_id"]: row["functional_pass"]
        for row in read_jsonl(cfg.out_path / "stage3_functional" / "functional_labels.jsonl")
        if row.get("functional_pass")
    }

    verified: list[dict[str, Any]] = []
    flagged_unnameable: list[dict[str, Any]] = []
    structural_noise: list[dict[str, Any]] = []
    low_coherence_unverified: list[dict[str, Any]] = []
    unevaluated_non_structural = 0

    for axis in axes:
        axis_id = axis["axis_id"]
        stats = axis["stats"]
        top_examples, bottom_examples = _merge_top_bottom_examples(axis)

        if stats.get("is_structural_noise", False):
            structural_noise.append(
                {
                    "axis_id": axis_id,
                    "method": axis["method"],
                    "feature_index": axis["feature_index"],
                    "structural_noise_score": stats["structural_noise_score"],
                    "structural_noise_reasons": stats["structural_noise_reasons"],
                    "stats": stats,
                    "top_examples": top_examples[:10],
                }
            )
            continue

        lbl = labels_by_id.get(axis_id)
        if lbl is None:
            unevaluated_non_structural += 1
            continue

        verif = verifs_by_id.get(axis_id)
        verif_metrics = verif.get("metrics") if verif else None
        is_unnameable = bool(lbl.get("is_unnameable") or lbl.get("label") == "UNNAMEABLE")
        passed_verif = bool(
            not is_unnameable
            and verif is not None
            and verif.get("verification_status") == "evaluated"
            and verif_metrics is not None
            and float(verif_metrics.get("balanced_accuracy", 0.0)) >= cfg.verify_threshold
        )

        fp_obj = func_by_id.get(axis_id) or lbl.get("functional_pass") or axis.get("functional_pass")

        if passed_verif:
            v_entry = {
                "axis_id": axis_id,
                "method": axis["method"],
                "feature_index": axis["feature_index"],
                "label": lbl["label"],
                "description": lbl["description"],
                "category": lbl.get("category", "semantic"),
                "verification_metrics": verif_metrics,
                "stats": stats,
                "top_examples": top_examples,
                "bottom_examples": bottom_examples,
            }
            if fp_obj is not None:
                v_entry["functional_pass"] = fp_obj
            verified.append(v_entry)
        else:
            flag_reason = "llm_unnameable" if is_unnameable else "failed_half_b_verification"
            entry = {
                "axis_id": axis_id,
                "method": axis["method"],
                "feature_index": axis["feature_index"],
                "flag_reason": flag_reason,
                "attempted_label": lbl["label"],
                "attempted_description": lbl["description"],
                "attempted_category": lbl.get("category", "unnameable"),
                "verification_status": verif.get("verification_status") if verif else "not_verified",
                "verification_metrics": verif_metrics,
                "stats": stats,
                "top_examples": top_examples,
                "bottom_examples": bottom_examples,
            }
            if fp_obj is not None:
                entry["functional_pass"] = fp_obj
            if _is_high_coherence(stats, cfg):
                flagged_unnameable.append(entry)
            else:
                low_coherence_unverified.append(entry)

    # Sort outputs cleanly.
    verified.sort(
        key=lambda r: (
            -float(r["verification_metrics"]["balanced_accuracy"]),
            -float(r["verification_metrics"]["cohens_kappa"]),
            -float(r["stats"]["coherence_score"]),
            r["axis_id"],
        )
    )
    flagged_unnameable.sort(
        key=lambda r: (
            -float(r["stats"]["coherence_score"]),
            -float(r["stats"]["kurtosis"]),
            r["axis_id"],
        )
    )
    structural_noise.sort(
        key=lambda r: (-float(r["structural_noise_score"]), r["axis_id"])
    )

    write_jsonl_atomic(out_dir / "labeled_verified.jsonl", verified)
    write_jsonl_atomic(out_dir / "flagged_unnameable.jsonl", flagged_unnameable)
    write_jsonl_atomic(out_dir / "structural_noise.jsonl", structural_noise)

    token_totals = _summarize_token_log(cfg.token_log_path)
    summary_md = _render_summary_markdown(
        cfg=cfg,
        stage1_manifest=stage1_manifest,
        stage2_manifest=stage2_manifest,
        stage3_manifest=stage3_manifest,
        stage4_manifest=stage4_manifest,
        verified=verified,
        flagged_unnameable=flagged_unnameable,
        structural_noise=structural_noise,
        low_coherence_unverified=low_coherence_unverified,
        unevaluated_non_structural=unevaluated_non_structural,
        token_totals=token_totals,
    )
    summary_path = out_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    manifest = {
        "stage": "report",
        "status": "complete",
        "completed_at": utc_now_iso(),
        "counts": {
            "verified": len(verified),
            "flagged_unnameable": len(flagged_unnameable),
            "structural_noise": len(structural_noise),
            "low_coherence_unverified": len(low_coherence_unverified),
            "unevaluated_non_structural": unevaluated_non_structural,
        },
        "files": {
            "labeled_verified": str(out_dir / "labeled_verified.jsonl"),
            "flagged_unnameable": str(out_dir / "flagged_unnameable.jsonl"),
            "structural_noise": str(out_dir / "structural_noise.jsonl"),
            "summary": str(summary_path),
        },
        "token_totals": token_totals,
    }
    write_json_atomic(out_dir / "report_manifest.json", manifest)
    logger.info(
        "Stage 5 complete: %d verified | %d flagged_unnameable | %d structural_noise | report -> %s",
        len(verified),
        len(flagged_unnameable),
        len(structural_noise),
        summary_path,
    )
    return manifest
