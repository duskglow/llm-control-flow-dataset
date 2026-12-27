"""Stage 3: Propose axis labels from Half A examples only."""

from __future__ import annotations

import logging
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
from axis_scout.llm_client import LocalLLMClient, compute_prompt_hash, extract_json_object

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a mechanistic interpretability researcher analyzing a single latent direction "
    "in a language model's middle-layer residual stream. "
    "In each snippet, the exact token where the activation was measured is wrapped in [[double brackets]]. "
    "Be strictly scientific and skeptical: only propose a label if most HIGH examples genuinely share "
    "a coherent semantic, pragmatic, or syntactic pattern that distinguishes them from the LOW examples. "
    "If you cannot find a genuine shared pattern, output \"UNNAMEABLE\". "
    "Respond ONLY with a valid JSON object."
)

_VALID_CATEGORIES = {"semantic", "pragmatic", "semantic_pragmatic", "surface_syntax", "unnameable"}
_UNNAMEABLE_TOKENS = {"unnameable", "unnamable", "unknown", "none", "n/a", "no pattern", "unclear", ""}


def build_label_messages(axis_record: dict[str, Any]) -> list[dict[str, str]]:
    """Construct Stage 3 prompt strictly from Half A examples only."""
    half_a = axis_record["half_a"]
    highs = half_a.get("high") or []
    lows = half_a.get("low") or []

    lines: list[str] = [
        f"Axis ID: {axis_record['axis_id']}",
        "",
        "HIGH-ACTIVATING CONTEXTS (peak token marked as [[token]]):",
    ]
    for i, ex in enumerate(highs, start=1):
        lines.append(f"H{i}. (act={ex['activation']:.3f}) {ex['marked_context']}")

    lines.append("")
    lines.append("LOW-ACTIVATING CONTEXTS (measured token marked as [[token]]):")
    for i, ex in enumerate(lows, start=1):
        lines.append(f"L{i}. (act={ex['activation']:.3f}) {ex['marked_context']}")

    lines.extend(
        [
            "",
            "Return a JSON object with exactly these keys:",
            "{",
            '  "label": "<concise label, max 8 words, OR exact string UNNAMEABLE>",',
            '  "description": "<1-sentence description of what pushes this axis high vs. low>",',
            '  "category": "<one of: semantic, pragmatic, surface_syntax, unnameable>"',
            "}",
            "",
            "Rules:",
            "- Keep `label` at most 8 words.",
            "- Use `UNNAMEABLE` and category `unnameable` if no genuine pattern unifies the HIGH contexts.",
            "- Do not include markdown prose outside the JSON object.",
        ]
    )

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def parse_label_response(raw_text: str) -> dict[str, Any]:
    """Parse and normalize Stage 3 JSON response."""
    data = extract_json_object(raw_text)
    raw_label = str(data.get("label", "")).strip()
    raw_desc = str(data.get("description", "")).strip()
    raw_cat = str(data.get("category", "")).strip().lower().replace("-", "_").replace(" ", "_")

    # Normalize UNNAMEABLE variants.
    if raw_label.lower() in _UNNAMEABLE_TOKENS or raw_cat == "unnameable":
        return {
            "label": "UNNAMEABLE",
            "description": raw_desc or "No reliable shared pattern identified.",
            "category": "unnameable",
            "is_unnameable": True,
        }

    # Enforce max 8 words on label.
    words = raw_label.split()
    label = " ".join(words[:8])

    # Normalize category string.
    if raw_cat in _VALID_CATEGORIES:
        category = raw_cat
    elif "syntax" in raw_cat or "surface" in raw_cat or "gramm" in raw_cat:
        category = "surface_syntax"
    elif "pragmat" in raw_cat:
        category = "pragmatic"
    elif "semant" in raw_cat:
        category = "semantic"
    else:
        category = "semantic"

    # Keep description to a concise single line.
    description = " ".join(raw_desc.split())
    if not description:
        description = f"Activates strongly on contexts exhibiting {label}."

    return {
        "label": label,
        "description": description,
        "category": category,
        "is_unnameable": False,
    }


def run_label(
    cfg: ScoutConfig,
    client: LocalLLMClient | None = None,
) -> dict[str, Any]:
    """Execute Stage 3 (label) on non-structural axes using Half A only."""
    stage2_axes_path = cfg.stage2_dir / "axes.jsonl"
    if not stage2_axes_path.exists():
        raise FileNotFoundError(
            f"Stage 2 output not found: {stage2_axes_path}. Run `axis_scout extract` first."
        )

    stage3_dir = ensure_dir(cfg.stage3_dir)
    labels_path = stage3_dir / "labels.jsonl"
    manifest_path = stage3_dir / "manifest.json"

    all_axes = read_jsonl(stage2_axes_path)
    candidates = [a for a in all_axes if not a["stats"].get("is_structural_noise", False)]
    if cfg.max_axes is not None:
        candidates = candidates[: cfg.max_axes]

    if not cfg.force and manifest_path.exists() and labels_path.exists():
        existing = read_json(manifest_path)
        if (
            existing.get("status") == "complete"
            and existing.get("api_model") == cfg.api_model
            and existing.get("max_axes") == cfg.max_axes
            and existing.get("n_labeled_axes") == len(candidates)
        ):
            logger.info(
                "Stage 3 (label) already complete (%d axes). Use --force to recompute.",
                existing.get("n_labeled_axes", 0),
            )
            return existing

    owns_client = client is None
    llm = client or LocalLLMClient(cfg)
    results: list[dict[str, Any]] = []
    n_unnameable = 0
    n_parse_errors = 0

    try:
        for idx, axis in enumerate(candidates, start=1):
            axis_id = axis["axis_id"]
            messages = build_label_messages(axis)

            parsed: dict[str, Any] | None = None
            last_raw = ""
            last_prompt_hash = ""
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
                                "Your previous reply was truncated or not valid JSON. "
                                "Keep any reasoning brief and reply ONLY with a complete, valid JSON object "
                                "containing keys `label`, `description`, and `category`."
                            ),
                        }
                    ]
                )
                chat_res = llm.chat_completion(
                    axis_id=axis_id,
                    stage="label",
                    messages=msg_payload,
                    max_tokens=current_max_tokens,
                    bypass_cache=(attempt > 0),
                    store_in_cache=False,
                )
                last_raw = chat_res.content
                last_prompt_hash = chat_res.prompt_hash
                cached_flag = chat_res.cached
                try:
                    parsed = parse_label_response(chat_res.content)
                    # Cache successful parse under the canonical attempt-0 prompt hash.
                    if not chat_res.cached:
                        h0 = compute_prompt_hash(
                            llm.api_model,
                            messages,
                            cfg.api_temperature,
                        )
                        llm.cache.put(
                            axis_id=axis_id,
                            stage="label",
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
                    extra = ""
                    if chat_res.finish_reason == "length" or chat_res.reasoning_chars > 0:
                        extra = (
                            f" [finish_reason={chat_res.finish_reason}, "
                            f"max_tokens={current_max_tokens}, reasoning_chars={chat_res.reasoning_chars}]"
                        )
                    logger.warning(
                        "Stage 3 JSON parse failed for %s (attempt %d)%s: %s",
                        axis_id,
                        attempt + 1,
                        extra,
                        exc,
                    )
                    if chat_res.finish_reason == "length" or not chat_res.content.strip():
                        current_max_tokens = min(max(current_max_tokens * 2, 2048), 8192)

            if parsed is None:
                n_parse_errors += 1
                n_unnameable += 1
                parsed = {
                    "label": "UNNAMEABLE",
                    "description": f"Failed to parse model response as JSON ({parse_error}).",
                    "category": "unnameable",
                    "is_unnameable": True,
                }
            elif parsed["is_unnameable"]:
                n_unnameable += 1

            row = {
                "axis_id": axis_id,
                "label": parsed["label"],
                "description": parsed["description"],
                "category": parsed["category"],
                "is_unnameable": parsed["is_unnameable"],
                "parse_error": parse_error if parsed["label"] == "UNNAMEABLE" and parse_error else None,
                "cached": cached_flag,
                "prompt_hash": last_prompt_hash,
                "raw_response": last_raw,
            }
            results.append(row)

            if idx % 10 == 0 or idx == len(candidates):
                write_jsonl_atomic(labels_path, results)
                stage_usage = llm.get_stage_usage("label")
                logger.info(
                    "Stage 3 progress: %d/%d axes labeled (%d unnameable, %d parse_errors, %d cached, %d api_calls).",
                    idx,
                    len(candidates),
                    n_unnameable,
                    n_parse_errors,
                    stage_usage["cache_hits"],
                    stage_usage["api_calls"],
                )

        usage = llm.get_stage_usage("label")
    finally:
        if results:
            write_jsonl_atomic(labels_path, results)
        if owns_client:
            llm.close()

    write_jsonl_atomic(labels_path, results)
    manifest = {
        "stage": "label",
        "status": "complete",
        "completed_at": utc_now_iso(),
        "api_base": cfg.api_base,
        "api_model": cfg.api_model,
        "max_axes": cfg.max_axes,
        "n_labeled_axes": len(results),
        "n_named_axes": len(results) - n_unnameable,
        "n_unnameable_axes": n_unnameable,
        "n_parse_errors": n_parse_errors,
        "token_usage": usage,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest
