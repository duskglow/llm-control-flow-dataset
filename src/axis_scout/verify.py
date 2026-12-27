"""Stage 4: Blind split-half verification on Half B examples only."""

from __future__ import annotations

import hashlib
import logging
import random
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
from axis_scout.metrics import compute_verification_metrics

logger = logging.getLogger(__name__)

_VERIFY_SYSTEM_PROMPT = (
    "You are performing a blind classification test for a proposed latent feature in a language model. "
    "You will be given ONLY a feature label, a 1-sentence description, and a numbered list of text snippets "
    "where the target token is marked in [[double brackets]]. "
    "Classify each item independently as \"HIGH\" (the feature strongly matches the target token in context) "
    "or \"LOW\" (the feature does not match or is weak/neutral). "
    "Respond ONLY with a valid JSON object."
)


def build_half_b_quiz(
    axis_record: dict[str, Any],
    n_high: int = 6,
    n_low: int = 6,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Construct a shuffled blind quiz strictly from Half B with zero Half A document overlap."""
    half_a_docs = set(axis_record["half_a"].get("doc_ids") or [])
    half_b = axis_record["half_b"]

    b_highs = [ex for ex in (half_b.get("high") or []) if ex["doc_id"] not in half_a_docs]
    high_doc_ids = {ex["doc_id"] for ex in b_highs}

    b_lows_pool = [
        ex
        for ex in (half_b.get("neutral_low_pool") or half_b.get("low") or [])
        if ex["doc_id"] not in half_a_docs and ex["doc_id"] not in high_doc_ids
    ]

    # Deterministic per-axis RNG derived from (seed, axis_id).
    digest = hashlib.sha256(f"{seed}:{axis_record['axis_id']}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))

    chosen_highs = b_highs[: min(n_high, len(b_highs))]
    if len(b_lows_pool) > n_low:
        chosen_lows = rng.sample(b_lows_pool, k=n_low)
    else:
        chosen_lows = list(b_lows_pool)

    # Strip activation scores from quiz items; keep ground truth strictly separate.
    items: list[dict[str, Any]] = []
    for ex in chosen_highs:
        items.append(
            {
                "doc_id": ex["doc_id"],
                "marked_context": ex["marked_context"],
                "ground_truth": 1,
            }
        )
    for ex in chosen_lows:
        items.append(
            {
                "doc_id": ex["doc_id"],
                "marked_context": ex["marked_context"],
                "ground_truth": 0,
            }
        )

    rng.shuffle(items)
    for idx, item in enumerate(items, start=1):
        item["item_id"] = idx
    return items


def build_verify_messages(
    label: str,
    description: str,
    quiz_items: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Construct Stage 4 blind prompt containing ONLY label, description, and stripped Half B items."""
    n = len(quiz_items)
    lines: list[str] = [
        f"Proposed Feature Label: {label}",
        f"Feature Description: {description}",
        "",
        f"Classify each of the {n} items below as HIGH or LOW based strictly on the label and description above.",
        "The measured token in each snippet is enclosed in [[double brackets]].",
        "",
        "ITEMS:",
    ]
    for item in quiz_items:
        lines.append(f"{item['item_id']}. {item['marked_context']}")

    lines.extend(
        [
            "",
            f'Return a JSON object mapping every item number ("1" through "{n}") to "HIGH" or "LOW":',
            "{",
            '  "predictions": {',
            '    "1": "HIGH",',
            '    "2": "LOW"',
            "  }",
            "}",
            "",
            "Rules:",
            f"- Include all {n} item numbers.",
            '- Use only "HIGH" or "LOW" as values.',
            "- Do not include markdown prose outside the JSON object.",
        ]
    )

    return [
        {"role": "system", "content": _VERIFY_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _parse_binary_label(val: Any) -> int | None:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        if val >= 0.5:
            return 1
        return 0
    s = str(val).strip().upper()
    if s in ("HIGH", "H", "1", "YES", "TRUE", "POSITIVE", "MATCH"):
        return 1
    if s in ("LOW", "L", "0", "NO", "FALSE", "NEGATIVE", "NEUTRAL", "NONE"):
        return 0
    if "HIGH" in s and "LOW" not in s:
        return 1
    if "LOW" in s and "HIGH" not in s:
        return 0
    return None


def parse_verify_response(raw_text: str, n_items: int) -> list[int | None]:
    """Parse LLM classification output into a list of length n_items (1=HIGH, 0=LOW, None=missing)."""
    data = extract_json_object(raw_text)
    pred_map: dict[int, int | None] = {}

    container = data.get("predictions", data)
    if isinstance(container, dict):
        for k, v in container.items():
            digits = "".join(ch for ch in str(k) if ch.isdigit())
            if not digits:
                continue
            item_num = int(digits)
            if 1 <= item_num <= n_items:
                pred_map[item_num] = _parse_binary_label(v)
    elif isinstance(container, list):
        for idx, entry in enumerate(container, start=1):
            if isinstance(entry, dict):
                item_num = int(entry.get("id") or entry.get("item") or entry.get("item_id") or idx)
                val = entry.get("prediction") or entry.get("label") or entry.get("class") or entry.get("score")
                if 1 <= item_num <= n_items:
                    pred_map[item_num] = _parse_binary_label(val)
            else:
                if idx <= n_items:
                    pred_map[idx] = _parse_binary_label(entry)
    else:
        raise ValueError(f"Unexpected predictions structure in verification output: {type(container)}")

    if not pred_map:
        raise ValueError("Parsed JSON contained zero item predictions.")

    return [pred_map.get(i) for i in range(1, n_items + 1)]


def run_verify(
    cfg: ScoutConfig,
    client: LocalLLMClient | None = None,
) -> dict[str, Any]:
    """Execute Stage 4 (verify) on Half B for all named axes from Stage 3."""
    stage2_axes_path = cfg.stage2_dir / "axes.jsonl"
    stage3_labels_path = cfg.stage3_dir / "labels.jsonl"
    if not stage2_axes_path.exists():
        raise FileNotFoundError(f"Stage 2 output not found: {stage2_axes_path}")
    if not stage3_labels_path.exists():
        raise FileNotFoundError(
            f"Stage 3 output not found: {stage3_labels_path}. Run `axis_scout label` first."
        )

    stage4_dir = ensure_dir(cfg.stage4_dir)
    verify_path = stage4_dir / "verifications.jsonl"
    manifest_path = stage4_dir / "manifest.json"

    axes_by_id = {row["axis_id"]: row for row in read_jsonl(stage2_axes_path)}
    labels = read_jsonl(stage3_labels_path)

    if not cfg.force and manifest_path.exists() and verify_path.exists():
        existing = read_json(manifest_path)
        if (
            existing.get("status") == "complete"
            and existing.get("api_model") == cfg.api_model
            and existing.get("n_total_axes") == len(labels)
        ):
            logger.info(
                "Stage 4 (verify) already complete (%d verified >= %.2f). Use --force to recompute.",
                existing.get("n_passed_verification", 0),
                cfg.verify_threshold,
            )
            return existing

    owns_client = client is None
    llm = client or LocalLLMClient(cfg)

    results: list[dict[str, Any]] = []
    n_skipped_unnameable = 0
    n_evaluated = 0
    n_passed = 0
    n_parse_errors = 0

    try:
        for idx, lbl_row in enumerate(labels, start=1):
            axis_id = lbl_row["axis_id"]
            axis = axes_by_id.get(axis_id)
            if axis is None:
                logger.warning("Skipping %s: missing in Stage 2 axes.jsonl.", axis_id)
                continue

            if lbl_row.get("is_unnameable") or lbl_row.get("label") == "UNNAMEABLE":
                n_skipped_unnameable += 1
                results.append(
                    {
                        "axis_id": axis_id,
                        "label": lbl_row["label"],
                        "description": lbl_row["description"],
                        "verification_status": "skipped_unnameable",
                        "passed": False,
                        "metrics": None,
                        "quiz_doc_ids": [],
                        "cached": False,
                    }
                )
                continue

            quiz_items = build_half_b_quiz(
                axis_record=axis,
                n_high=cfg.quiz_high_count,
                n_low=cfg.quiz_low_count,
                seed=cfg.seed,
            )
            if len(quiz_items) < 2:
                results.append(
                    {
                        "axis_id": axis_id,
                        "label": lbl_row["label"],
                        "description": lbl_row["description"],
                        "verification_status": "insufficient_half_b_data",
                        "passed": False,
                        "metrics": None,
                        "quiz_doc_ids": [it["doc_id"] for it in quiz_items],
                        "cached": False,
                    }
                )
                continue

            n_evaluated += 1
            messages = build_verify_messages(
                label=lbl_row["label"],
                description=lbl_row["description"],
                quiz_items=quiz_items,
            )

            preds: list[int | None] | None = None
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
                                "Your previous reply was truncated or could not be parsed. "
                                "Keep any reasoning brief and reply ONLY with JSON like "
                                f'{{"predictions": {{"1": "HIGH", ..., "{len(quiz_items)}": "LOW"}}}}.'
                            ),
                        }
                    ]
                )
                chat_res = llm.chat_completion(
                    axis_id=axis_id,
                    stage="verify",
                    messages=msg_payload,
                    max_tokens=current_max_tokens,
                    bypass_cache=(attempt > 0),
                    store_in_cache=False,
                )
                last_raw = chat_res.content
                last_hash = chat_res.prompt_hash
                cached_flag = chat_res.cached
                try:
                    preds = parse_verify_response(chat_res.content, n_items=len(quiz_items))
                    if not chat_res.cached:
                        h0 = compute_prompt_hash(
                            llm.api_model,
                            messages,
                            cfg.api_temperature,
                        )
                        llm.cache.put(
                            axis_id=axis_id,
                            stage="verify",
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
                        "Stage 4 parse failed for %s (attempt %d)%s: %s",
                        axis_id,
                        attempt + 1,
                        extra,
                        exc,
                    )
                    if chat_res.finish_reason == "length" or not chat_res.content.strip():
                        current_max_tokens = min(max(current_max_tokens * 2, 2048), 8192)

            y_true = [int(it["ground_truth"]) for it in quiz_items]
            if preds is None:
                n_parse_errors += 1
                preds = [None] * len(quiz_items)
                status = "parse_error"
            else:
                status = "evaluated"

            metrics = compute_verification_metrics(y_true=y_true, y_pred=preds)
            passed = bool(
                status == "evaluated"
                and metrics["balanced_accuracy"] >= cfg.verify_threshold
            )
            if passed:
                n_passed += 1

            results.append(
                {
                    "axis_id": axis_id,
                    "label": lbl_row["label"],
                    "description": lbl_row["description"],
                    "category": lbl_row.get("category"),
                    "verification_status": status,
                    "passed": passed,
                    "metrics": metrics,
                    "y_true": y_true,
                    "y_pred": preds,
                    "quiz_doc_ids": [it["doc_id"] for it in quiz_items],
                    "parse_error": parse_error if status == "parse_error" else None,
                    "cached": cached_flag,
                    "prompt_hash": last_hash,
                    "raw_response": last_raw,
                }
            )

            if idx % 10 == 0 or idx == len(labels):
                write_jsonl_atomic(verify_path, results)
                stage_usage = llm.get_stage_usage("verify")
                logger.info(
                    "Stage 4 progress: %d/%d processed (%d evaluated, %d passed >= %.2f, %d cached, %d api_calls).",
                    idx,
                    len(labels),
                    n_evaluated,
                    n_passed,
                    cfg.verify_threshold,
                    stage_usage["cache_hits"],
                    stage_usage["api_calls"],
                )

        usage = llm.get_stage_usage("verify")
    finally:
        if results:
            write_jsonl_atomic(verify_path, results)
        if owns_client:
            llm.close()

    write_jsonl_atomic(verify_path, results)
    manifest = {
        "stage": "verify",
        "status": "complete",
        "completed_at": utc_now_iso(),
        "api_base": cfg.api_base,
        "api_model": cfg.api_model,
        "verify_threshold": cfg.verify_threshold,
        "n_total_axes": len(results),
        "n_skipped_unnameable": n_skipped_unnameable,
        "n_evaluated": n_evaluated,
        "n_passed_verification": n_passed,
        "n_failed_verification": n_evaluated - n_passed,
        "n_parse_errors": n_parse_errors,
        "token_usage": usage,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest
