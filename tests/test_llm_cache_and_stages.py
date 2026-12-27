"""Tests for LLM client caching, JSON parsing, retry logic, and Half A / Half B isolation."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from axis_scout.config import ScoutConfig
from axis_scout.io_utils import read_jsonl
from axis_scout.label import build_label_messages, parse_label_response
from axis_scout.llm_client import LocalLLMClient, extract_json_object
from axis_scout.verify import build_verify_messages, parse_verify_response


def test_extract_json_object_handles_think_tags_and_fences():
    raw = """<think>Let me consider the examples carefully... {"not": "this"}</think>
Here is the structured answer:
```json
{"label": "Clinical diagnostic hedging", "description": "Fires on cautious medical phrasing.", "category": "pragmatic"}
```"""
    obj = extract_json_object(raw)
    assert obj["label"] == "Clinical diagnostic hedging"
    assert obj["category"] == "pragmatic"

    # Also handle templates that pre-fill `<think>` so only `</think>` appears in completion.
    raw_prefilled = 'Reasoning with {"braces": 1} inside it.\n</think>\n{"label": "Code identifiers", "description": "Fires on code vars.", "category": "surface_syntax"}'
    obj2 = extract_json_object(raw_prefilled)
    assert obj2["label"] == "Code identifiers"


def test_label_retries_with_higher_max_tokens_on_length_truncation_and_honors_flags(tmp_path: Path):
    from axis_scout.io_utils import ensure_dir, write_jsonl_atomic
    from axis_scout.label import run_label
    from axis_scout.llm_client import compute_prompt_hash

    stage2 = ensure_dir(tmp_path / "stage2_extract")
    axis = {
        "axis_id": "sae_00001",
        "method": "sae",
        "feature_index": 1,
        "stats": {"is_structural_noise": False, "coherence_score": 5.0},
        "half_a": {
            "high": [{"doc_id": "a1", "activation": 5.0, "marked_context": "var [[foo]] = 1"}],
            "low": [{"doc_id": "a2", "activation": 0.0, "marked_context": "hello [[world]]"}],
            "doc_ids": ["a1", "a2"],
        },
        "half_b": {"high": [], "low": [], "neutral_low_pool": [], "doc_ids": []},
    }
    write_jsonl_atomic(stage2 / "axes.jsonl", [axis])

    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            # Simulate thinking model exhausting 512 max_tokens in reasoning_content -> empty content.
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"content": "", "reasoning_content": "long thought " * 80},
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 512, "total_tokens": 612},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"label": "Code variable names", "description": "Fires on identifiers.", "category": "surface_syntax"}'
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
            },
        )

    cfg = ScoutConfig(
        api_base="http://mock.local/v1",
        api_model="qwen3-local",
        api_max_tokens=512,
        api_disable_thinking=True,
        api_reasoning_effort="low",
        api_json_mode=True,
        out_dir=str(tmp_path),
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as hc, LocalLLMClient(cfg, http_client=hc) as llm:
        m3 = run_label(cfg, client=llm)

    assert m3["n_parse_errors"] == 0
    assert m3["n_named_axes"] == 1
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["max_tokens"] == 512
    assert seen_payloads[1]["max_tokens"] == 2048  # auto-expanded after length truncation
    assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen_payloads[0]["reasoning_effort"] == "low"
    assert seen_payloads[0]["response_format"] == {"type": "json_object"}

    # Also confirm legacy 512-token cache entries remain valid when api_max_tokens is raised to 2048.
    cfg2 = ScoutConfig(api_base="http://mock.local/v1", api_model="legacy-m", api_max_tokens=2048, out_dir=str(tmp_path))
    msgs = [{"role": "user", "content": "cached prompt"}]
    legacy_hash = compute_prompt_hash("legacy-m", msgs, 0.0, max_tokens=512)
    with LocalLLMClient(cfg2) as llm2:
        llm2.cache.put("sae_99", "label", legacy_hash, "legacy-m", '{"label":"Cached","description":"d","category":"semantic"}', 10, 5, 15)
        hit = llm2.chat_completion("sae_99", "label", msgs)
        assert hit.cached is True
        assert '"Cached"' in hit.content


def test_parse_label_response_normalizes_unnameable_and_word_cap():
    res_un = parse_label_response('{"label": "unnameable", "description": "Mixed bag", "category": "semantic"}')
    assert res_un["label"] == "UNNAMEABLE"
    assert res_un["is_unnameable"] is True
    assert res_un["category"] == "unnameable"

    res_long = parse_label_response(
        '{"label": "one two three four five six seven eight nine ten", "description": "Desc.", "category": "surface-syntax"}'
    )
    assert len(res_long["label"].split()) == 8
    assert res_long["category"] == "surface_syntax"
    assert res_long["is_unnameable"] is False


def test_parse_verify_response_supports_dict_and_list_formats():
    raw_dict = '{"predictions": {"1": "HIGH", "2": "low", "3": "High", "4": "LOW"}}'
    assert parse_verify_response(raw_dict, n_items=4) == [1, 0, 1, 0]

    raw_list = '{"predictions": [{"id": 1, "label": "LOW"}, {"id": 2, "label": "HIGH"}]}'
    assert parse_verify_response(raw_list, n_items=2) == [0, 1]


def test_llm_client_disk_cache_and_transient_retry(tmp_path: Path):
    call_counter = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_counter["count"] += 1
        # Simulate transient 503 on first attempt, succeed on second.
        if call_counter["count"] == 1:
            return httpx.Response(503, text="overloaded")
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "test-llm"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"label": "Legal attribution", "description": "Cites statutes.", "category": "semantic"}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
            },
        )

    transport = httpx.MockTransport(handler)
    cfg = ScoutConfig(
        api_base="http://mock.local/v1",
        api_model="test-llm",
        out_dir=str(tmp_path),
        api_max_retries=3,
    )

    messages = [{"role": "user", "content": "Analyze axis 1"}]
    with httpx.Client(transport=transport) as hc, LocalLLMClient(cfg, http_client=hc) as client:
        r1 = client.chat_completion("sae_00001", "label", messages)
        assert r1.cached is False
        assert r1.total_tokens == 145
        assert call_counter["count"] == 2  # 1 failed 503 + 1 success

        # Second identical call must come from SQLite cache without hitting HTTP.
        r2 = client.chat_completion("sae_00001", "label", messages)
        assert r2.cached is True
        assert r2.content == r1.content
        assert call_counter["count"] == 2

        usage = client.get_stage_usage("label")
        assert usage["api_calls"] == 1
        assert usage["cache_hits"] == 1
        assert usage["saved_tokens_from_cache"] == 145

    # Token log should have exactly 1 fresh API entry.
    log_rows = read_jsonl(cfg.token_log_path)
    assert len(log_rows) == 1
    assert log_rows[0]["total_tokens"] == 145


def test_stage3_and_stage4_prompts_enforce_strict_half_isolation():
    axis = {
        "axis_id": "svd_00000",
        "half_a": {
            "high": [{"doc_id": "a1", "activation": 9.123, "marked_context": "HALF_A_SECRET_HIGH [[alpha]]"}],
            "low": [{"doc_id": "a2", "activation": -1.5, "marked_context": "HALF_A_SECRET_LOW [[beta]]"}],
            "doc_ids": ["a1", "a2"],
        },
        "half_b": {
            "high": [{"doc_id": "b1", "activation": 8.765, "marked_context": "HALF_B_HELD_OUT [[gamma]]"}],
            "low": [{"doc_id": "b2", "activation": -2.1, "marked_context": "HALF_B_NEUTRAL [[delta]]"}],
            "neutral_low_pool": [{"doc_id": "b2", "activation": -2.1, "marked_context": "HALF_B_NEUTRAL [[delta]]"}],
            "doc_ids": ["b1", "b2"],
        },
    }

    lbl_msgs = build_label_messages(axis)
    lbl_text = "\n".join(m["content"] for m in lbl_msgs)
    assert "HALF_A_SECRET_HIGH" in lbl_text
    assert "HALF_B_HELD_OUT" not in lbl_text
    assert "HALF_B_NEUTRAL" not in lbl_text

    quiz = [
        {"item_id": 1, "doc_id": "b1", "marked_context": "HALF_B_HELD_OUT [[gamma]]", "ground_truth": 1},
        {"item_id": 2, "doc_id": "b2", "marked_context": "HALF_B_NEUTRAL [[delta]]", "ground_truth": 0},
    ]
    ver_msgs = build_verify_messages("Test Label", "Test description.", quiz)
    ver_text = "\n".join(m["content"] for m in ver_msgs)
    assert "HALF_B_HELD_OUT" in ver_text
    assert "HALF_A_SECRET_HIGH" not in ver_text
    assert "8.765" not in ver_text
    assert "9.123" not in ver_text
