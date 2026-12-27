"""Part 1: Functional 'state transition' (identity + opcode) second-pass labeling."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

from axis_scout.config import ScoutConfig
from axis_scout.io_utils import (
    ensure_dir,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_json_atomic,
    write_jsonl_atomic,
)
from axis_scout.llm_client import LocalLLMClient, compute_prompt_hash, extract_json_object
from axis_scout.model_lens import (
    AxisProjector,
    compute_decoder_logit_lens,
    load_base_model_and_tokenizer,
    resolve_run_model_and_layer,
    stream_merge_jsonl_field,
)

logger = logging.getLogger(__name__)

VALID_ROLE_ESTIMATES = {"direct_logit_writer", "indirect_kv_state_writer", "mixed"}
VALID_CONFIDENCES = {"high", "medium", "low", "still_unknown"}

_FUNCTIONAL_SYSTEM_PROMPT = (
    "You are a mechanistic interpretability researcher analyzing a middle-layer residual-stream "
    "direction that previously resisted static category naming. "
    "Do NOT force a static noun or topic label. Instead, analyze this axis strictly as an "
    "IDENTITY + OPCODE (a computational state transition in the transformer's residual stream): "
    "what triggers it, what computational/syntactic/discourse state precedes the [[firing token]], "
    "what state change, constraint, or KV-routing flag it imposes on what follows, and what "
    "continuation would violate that constraint. "
    "When unembedding logit shifts (d_i -> RMSNorm -> W_U) are provided, use them to judge whether "
    "this axis writes directly to next-token logits (`direct_logit_writer`), writes an internal "
    "state flag read by later layers via attention/KV cache (`indirect_kv_state_writer`), or both (`mixed`). "
    "Respond ONLY with a single valid JSON object matching the exact schema requested."
)


def _format_logit_list(entries: Sequence[dict[str, Any]]) -> str:
    parts = [f"{e['token_str']!r} ({e['logit']:+.2f})" for e in entries]
    return ", ".join(parts) if parts else "(none)"


def build_functional_messages(
    axis_record: dict[str, Any],
    logit_lens: dict[str, list[dict[str, Any]]] | None = None,
    max_high: int = 12,
    max_low: int = 5,
) -> list[dict[str, str]]:
    """Build the Part 1 identity + opcode prompt with context spans and optional logit lens."""
    axis_id = str(axis_record["axis_id"])

    # Support both report records (top_examples/bottom_examples) and stage2 records (half_a/half_b).
    if "top_examples" in axis_record:
        highs = list(axis_record.get("top_examples") or [])[:max_high]
        lows = list(axis_record.get("bottom_examples") or [])[:max_low]
    else:
        ha = axis_record.get("half_a") or {}
        hb = axis_record.get("half_b") or {}
        highs = sorted(
            list(ha.get("high") or []) + list(hb.get("high") or []),
            key=lambda e: -float(e.get("activation", 0.0)),
        )[:max_high]
        lows = sorted(
            list(ha.get("low") or []) + list(hb.get("low") or []),
            key=lambda e: float(e.get("activation", 0.0)),
        )[:max_low]

    lines: list[str] = [
        f"Axis ID: {axis_id}",
    ]

    prior_label = axis_record.get("attempted_label") or axis_record.get("label")
    prior_reason = axis_record.get("flag_reason")
    if prior_label or prior_reason:
        lines.append(
            f"Prior static-pass outcome: label={prior_label!r}, reason={prior_reason or 'unverified'}"
        )

    if logit_lens:
        lines.extend(
            [
                "",
                "DECODER LOGIT LENS (d_i -> final RMSNorm -> W_U):",
                f"- Top promoted next tokens: {_format_logit_list(logit_lens.get('top_promoted') or [])}",
                f"- Top suppressed next tokens: {_format_logit_list(logit_lens.get('top_suppressed') or [])}",
            ]
        )

    lines.extend(
        [
            "",
            "TOP-ACTIVATING CONTEXTS (firing token position marked as [[token]]):",
        ]
    )
    for idx, ex in enumerate(highs, start=1):
        lines.append(f"H{idx}. (act={float(ex.get('activation', 0.0)):.3f}) {ex.get('marked_context', '')}")

    if lows:
        lines.extend(
            [
                "",
                "LOW-ACTIVATING CONTRAST CONTEXTS:",
            ]
        )
        for idx, ex in enumerate(lows, start=1):
            lines.append(f"L{idx}. (act={float(ex.get('activation', 0.0)):.3f}) {ex.get('marked_context', '')}")

    lines.extend(
        [
            "",
            "Return a single JSON object with these EXACT fields:",
            "{",
            f'  "axis_id": "{axis_id}",',
            '  "identity": "<short description of recurring trigger/pattern, or exact string disjoint_triggers if surface forms vary wildly>",',
            '  "pre_state": "<what expectation, syntax, or context state is active right before the firing token>",',
            '  "transition_effect": "<what state change, constraint, or routing flag this token imposes on what follows>",',
            '  "violating_continuation": "<a concrete example of a continuation that would contradict this axis>",',
            '  "role_estimate": "<one of: direct_logit_writer, indirect_kv_state_writer, mixed>",',
            '  "confidence": "<one of: high, medium, low, still_unknown>"',
            "}",
            "",
            "Rules:",
            '- Use "disjoint_triggers" for `identity` if surface forms vary wildly without a single lexical trigger.',
            '- `role_estimate` MUST be exactly one of: "direct_logit_writer", "indirect_kv_state_writer", "mixed".',
            '- `confidence` MUST be exactly one of: "high", "medium", "low", "still_unknown".',
            "- Output ONLY the JSON object, with no prose outside it.",
        ]
    )

    return [
        {"role": "system", "content": _FUNCTIONAL_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _normalize_role(raw: str) -> str:
    val = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if val in VALID_ROLE_ESTIMATES:
        return val
    if "direct" in val and ("kv" in val or "indirect" in val or "mixed" in val):
        return "mixed"
    if "direct" in val or "logit" in val:
        return "direct_logit_writer"
    if "kv" in val or "indirect" in val or "state" in val:
        return "indirect_kv_state_writer"
    return "mixed"


def _normalize_confidence(raw: str) -> str:
    val = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if val in VALID_CONFIDENCES:
        return val
    if "unknown" in val or "none" in val or "unclear" in val:
        return "still_unknown"
    if "high" in val:
        return "high"
    if "med" in val:
        return "medium"
    if "low" in val:
        return "low"
    return "still_unknown"


def parse_functional_response(raw_text: str, axis_id: str) -> dict[str, Any]:
    """Parse and validate the 7-field Part 1 functional-pass JSON response."""
    data = extract_json_object(raw_text)

    required_text_fields = ("identity", "pre_state", "transition_effect", "violating_continuation")
    missing = [k for k in required_text_fields if not str(data.get(k, "")).strip()]
    if missing:
        raise ValueError(f"Missing required functional_pass fields: {missing}")

    identity = " ".join(str(data["identity"]).split())
    if identity.lower() in ("disjoint triggers", "disjoint_triggers"):
        identity = "disjoint_triggers"

    return {
        "axis_id": str(axis_id),
        "identity": identity,
        "pre_state": " ".join(str(data["pre_state"]).split()),
        "transition_effect": " ".join(str(data["transition_effect"]).split()),
        "violating_continuation": " ".join(str(data["violating_continuation"]).split()),
        "role_estimate": _normalize_role(str(data.get("role_estimate", "mixed"))),
        "confidence": _normalize_confidence(str(data.get("confidence", "still_unknown"))),
    }


def _select_target_axes(
    cfg: ScoutConfig,
    source: str = "flagged_unnameable",
    axis_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Load candidate axes for the functional state-transition pass."""
    out_dir = cfg.out_path
    flagged_path = out_dir / "flagged_unnameable.jsonl"
    stage2_axes_path = cfg.stage2_dir / "axes.jsonl"
    stage3_labels_path = cfg.stage3_dir / "labels.jsonl"

    by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []

    if flagged_path.exists():
        for row in read_jsonl(flagged_path):
            by_id[row["axis_id"]] = row
            if source in ("flagged_unnameable", "unverified", "all"):
                ordered.append(row)

    if source in ("unverified", "all") or axis_ids:
        # Also index non-structural axes from stage2/stage3 in case user requested specific IDs
        # or flagged_unnameable.jsonl hasn't been generated yet.
        labels_by_id = {r["axis_id"]: r for r in read_jsonl(stage3_labels_path)}
        if stage2_axes_path.exists():
            for row in read_jsonl(stage2_axes_path):
                aid = row["axis_id"]
                if aid in by_id:
                    continue
                if row.get("stats", {}).get("is_structural_noise", False) and not axis_ids:
                    continue
                lbl = labels_by_id.get(aid)
                merged = dict(row)
                if lbl:
                    merged["attempted_label"] = lbl.get("label")
                    merged["attempted_description"] = lbl.get("description")
                    merged["is_unnameable"] = lbl.get("is_unnameable", False)
                by_id[aid] = merged
                if source == "all" or (
                    source == "unverified" and (lbl is None or lbl.get("is_unnameable"))
                ):
                    ordered.append(merged)

    if axis_ids:
        selected: list[dict[str, Any]] = []
        missing_ids: list[str] = []
        for aid in dict.fromkeys(a.strip() for a in axis_ids if a.strip()):
            if aid in by_id:
                selected.append(by_id[aid])
            else:
                missing_ids.append(aid)
        if missing_ids:
            logger.warning("Requested axis IDs not found in out_dir: %s", missing_ids)
        ordered = selected

    if cfg.max_axes is not None and not axis_ids:
        ordered = ordered[: cfg.max_axes]

    if not ordered:
        raise ValueError(
            f"No candidate axes found for functional pass (source={source!r}, out_dir={out_dir})."
        )
    return ordered


def persist_functional_pass(
    out_dir: Path,
    functional_by_axis_id: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Persist nested `functional_pass` results back into existing axis metadata files non-destructively."""
    targets = {
        "flagged_unnameable.jsonl": out_dir / "flagged_unnameable.jsonl",
        "labeled_verified.jsonl": out_dir / "labeled_verified.jsonl",
        "stage3_label/labels.jsonl": out_dir / "stage3_label" / "labels.jsonl",
        "stage2_extract/axes.jsonl": out_dir / "stage2_extract" / "axes.jsonl",
    }
    counts: dict[str, int] = {}
    for name, path in targets.items():
        if path.exists():
            n = stream_merge_jsonl_field(path, functional_by_axis_id, field_name="functional_pass")
            counts[name] = n
            logger.info("Persisted functional_pass into %s (%d axes updated).", name, n)
    return counts


def run_functional_label(
    cfg: ScoutConfig,
    source: str = "flagged_unnameable",
    axis_ids: Sequence[str] | None = None,
    use_logit_lens: bool = True,
    logit_lens_topk: int = 10,
    client: LocalLLMClient | None = None,
    model: Any | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Execute Part 1: functional state-transition labeling on flagged/unlabelled axes."""
    candidates = _select_target_axes(cfg, source=source, axis_ids=axis_ids)
    func_dir = ensure_dir(cfg.out_path / "stage3_functional")
    func_jsonl = func_dir / "functional_labels.jsonl"
    manifest_path = func_dir / "manifest.json"

    # Compute decoder logit-lens projections (d_i -> RMSNorm -> W_U) when model weights are available.
    logit_lens_by_feat: dict[int, dict[str, list[dict[str, Any]]]] = {}
    if use_logit_lens:
        try:
            projector = AxisProjector.from_out_dir(cfg.out_path)
            if model is None or tokenizer is None:
                model_name, _ = resolve_run_model_and_layer(cfg)
                logger.info("Loading base model '%s' for decoder logit-lens computation...", model_name)
                model, tokenizer, _ = load_base_model_and_tokenizer(
                    model_name,
                    device_pref=cfg.device,
                    dtype_pref=cfg.dtype,
                )
            feat_indices = [int(a["feature_index"]) for a in candidates if "feature_index" in a]
            logit_lens_by_feat = compute_decoder_logit_lens(
                model=model,
                tokenizer=tokenizer,
                projector=projector,
                feature_indices=feat_indices,
                top_k=logit_lens_topk,
            )
            logger.info(
                "Computed RMSNorm -> W_U logit lens for %d candidate axes.",
                len(logit_lens_by_feat),
            )
        except Exception as exc:
            logger.warning(
                "Continuing functional pass without logit-lens shifts (%s).", exc
            )

    # Load any prior functional_labels so incremental targeted runs (--axis-ids / --max-axes)
    # preserve earlier results cleanly.
    existing_by_id: dict[str, dict[str, Any]] = {
        r["axis_id"]: r for r in read_jsonl(func_jsonl)
    }

    owns_client = client is None
    llm = client or LocalLLMClient(cfg)
    new_results: dict[str, dict[str, Any]] = {}
    n_parse_errors = 0
    role_counts: dict[str, int] = {}
    conf_counts: dict[str, int] = {}

    try:
        for idx, axis in enumerate(candidates, start=1):
            axis_id = str(axis["axis_id"])
            feat_idx = int(axis.get("feature_index", -1))
            lens = logit_lens_by_feat.get(feat_idx)
            messages = build_functional_messages(axis, logit_lens=lens)

            parsed: dict[str, Any] | None = None
            last_raw = ""
            last_hash = ""
            cached_flag = False
            parse_error: str | None = None
            current_max_tokens = cfg.api_max_tokens

            for attempt in range(2):
                msg_payload = (
                    messages
                    if attempt == 0
                    else messages
                    + [
                        {
                            "role": "user",
                            "content": (
                                "Your previous reply was truncated or missing required fields. "
                                "Keep reasoning brief and return ONLY a single valid JSON object with keys: "
                                "`axis_id`, `identity`, `pre_state`, `transition_effect`, "
                                "`violating_continuation`, `role_estimate`, `confidence`."
                            ),
                        }
                    ]
                )
                chat_res = llm.chat_completion(
                    axis_id=axis_id,
                    stage="functional_label",
                    messages=msg_payload,
                    max_tokens=current_max_tokens,
                    bypass_cache=(attempt > 0),
                    store_in_cache=False,
                )
                last_raw = chat_res.content
                last_hash = chat_res.prompt_hash
                cached_flag = chat_res.cached
                try:
                    parsed = parse_functional_response(chat_res.content, axis_id=axis_id)
                    if not chat_res.cached:
                        h0 = compute_prompt_hash(
                            llm.api_model,
                            messages,
                            cfg.api_temperature,
                        )
                        llm.cache.put(
                            axis_id=axis_id,
                            stage="functional_label",
                            prompt_hash=h0,
                            api_model=llm.api_model,
                            content=chat_res.content,
                            prompt_tokens=chat_res.prompt_tokens,
                            completion_tokens=chat_res.completion_tokens,
                            total_tokens=chat_res.total_tokens,
                        )
                    break
                except ValueError as exc:
                    parse_error = str(exc)
                    logger.warning(
                        "Functional pass parse failed for %s (attempt %d, finish_reason=%s): %s",
                        axis_id,
                        attempt + 1,
                        chat_res.finish_reason,
                        exc,
                    )
                    if chat_res.finish_reason == "length" or not chat_res.content.strip():
                        current_max_tokens = min(max(current_max_tokens * 2, 2048), 8192)

            if parsed is None:
                n_parse_errors += 1
                parsed = {
                    "axis_id": axis_id,
                    "identity": "disjoint_triggers",
                    "pre_state": "Unparsed functional-pass response.",
                    "transition_effect": f"Parse error: {parse_error}",
                    "violating_continuation": "N/A",
                    "role_estimate": "mixed",
                    "confidence": "still_unknown",
                }

            role_counts[parsed["role_estimate"]] = role_counts.get(parsed["role_estimate"], 0) + 1
            conf_counts[parsed["confidence"]] = conf_counts.get(parsed["confidence"], 0) + 1

            record = {
                "axis_id": axis_id,
                "feature_index": feat_idx,
                "functional_pass": parsed,
                "logit_lens": lens,
                "parse_error": parse_error if parsed["confidence"] == "still_unknown" and parse_error else None,
                "cached": cached_flag,
                "prompt_hash": last_hash,
                "raw_response": last_raw,
            }
            existing_by_id[axis_id] = record
            new_results[axis_id] = parsed

            if idx % 10 == 0 or idx == len(candidates):
                write_jsonl_atomic(func_jsonl, existing_by_id.values())
                usage_now = llm.get_stage_usage("functional_label")
                logger.info(
                    "Functional pass progress: %d/%d axes (%d parse_errors, %d cached, %d api_calls).",
                    idx,
                    len(candidates),
                    n_parse_errors,
                    usage_now["cache_hits"],
                    usage_now["api_calls"],
                )

        usage = llm.get_stage_usage("functional_label")
    finally:
        if existing_by_id:
            write_jsonl_atomic(func_jsonl, existing_by_id.values())
        if owns_client:
            llm.close()

    # Persist nested `functional_pass` objects back into existing metadata files without overwriting static labels.
    persisted_counts = persist_functional_pass(cfg.out_path, new_results)

    manifest = {
        "stage": "functional_label",
        "status": "complete",
        "completed_at": utc_now_iso(),
        "api_base": cfg.api_base,
        "api_model": cfg.api_model,
        "source": source,
        "n_processed": len(candidates),
        "n_total_functional_labels": len(existing_by_id),
        "n_parse_errors": n_parse_errors,
        "used_logit_lens": bool(logit_lens_by_feat),
        "role_counts": role_counts,
        "confidence_counts": conf_counts,
        "persisted_updates": persisted_counts,
        "token_usage": usage,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest
