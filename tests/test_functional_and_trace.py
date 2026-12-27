"""Unit and integration tests for Part 1 (functional_label) and Part 2 (trace_prompt)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from axis_scout.config import ScoutConfig
from axis_scout.functional_label import (
    VALID_CONFIDENCES,
    VALID_ROLE_ESTIMATES,
    build_functional_messages,
    parse_functional_response,
    run_functional_label,
)
from axis_scout.io_utils import ensure_dir, read_jsonl, write_json_atomic, write_jsonl_atomic
from axis_scout.llm_client import LocalLLMClient
from axis_scout.trace_prompt import _compute_kl_and_deltas, render_trace_markdown


def test_functional_prompt_and_schema_validation():
    axis_rec = {
        "axis_id": "sae_00961",
        "feature_index": 961,
        "flag_reason": "failed_half_b_verification",
        "attempted_label": "Temporal and discourse adverbial markers",
        "top_examples": [
            {"activation": 3.1, "marked_context": "He paused, [[then]] opened the door."},
            {"activation": 2.9, "marked_context": "They waited, [[until]] the bell rang."},
        ],
        "bottom_examples": [
            {"activation": 0.0, "marked_context": "A [[red]] brick sat on the table."},
        ],
    }
    lens = {
        "top_promoted": [{"token_id": 1, "token_str": " she", "logit": 4.12}],
        "top_suppressed": [{"token_id": 2, "token_str": " is", "logit": -2.55}],
    }
    msgs = build_functional_messages(axis_rec, logit_lens=lens)
    user_text = msgs[-1]["content"]
    assert "DECODER LOGIT LENS" in user_text
    assert "' she' (+4.12)" in user_text
    assert "[[then]]" in user_text
    assert "disjoint_triggers" in user_text

    parsed = parse_functional_response(
        json.dumps(
            {
                "axis_id": "ignored_wrong_id",
                "identity": "clause-level temporal pivot",
                "pre_state": "Completed prior event clause awaiting sequential continuation.",
                "transition_effect": "Opens a follow-on event slot expecting a past-tense verb phrase.",
                "violating_continuation": "He paused, then table mountain blue.",
                "role_estimate": "indirect_kv_state_writer",
                "confidence": "high",
            }
        ),
        axis_id="sae_00961",
    )
    assert parsed["axis_id"] == "sae_00961"
    assert parsed["role_estimate"] in VALID_ROLE_ESTIMATES
    assert parsed["confidence"] in VALID_CONFIDENCES
    assert parsed["role_estimate"] == "indirect_kv_state_writer"

    with pytest.raises(ValueError, match="Missing required functional_pass fields"):
        parse_functional_response('{"identity": "only one field"}', axis_id="sae_00961")


def test_functional_label_persists_nested_without_overwriting_static_labels(tmp_path: Path):
    # Create synthetic flagged_unnameable.jsonl, stage3_label/labels.jsonl, and stage2_extract/axes.jsonl
    stage2 = ensure_dir(tmp_path / "stage2_extract")
    stage3 = ensure_dir(tmp_path / "stage3_label")

    flagged_row = {
        "axis_id": "sae_00007",
        "method": "sae",
        "feature_index": 7,
        "flag_reason": "llm_unnameable",
        "attempted_label": "UNNAMEABLE",
        "attempted_description": "Static pass could not name.",
        "stats": {"coherence_score": 5.1, "kurtosis": 20.0},
        "top_examples": [{"activation": 2.5, "marked_context": "[[Why]] is the sky blue?"}],
        "bottom_examples": [{"activation": 0.0, "marked_context": "The [[rock]] fell."}],
    }
    write_jsonl_atomic(tmp_path / "flagged_unnameable.jsonl", [flagged_row])
    write_jsonl_atomic(
        stage3 / "labels.jsonl",
        [
            {
                "axis_id": "sae_00007",
                "label": "UNNAMEABLE",
                "description": "Static pass could not name.",
                "category": "unnameable",
                "is_unnameable": True,
            }
        ],
    )
    write_jsonl_atomic(
        stage2 / "axes.jsonl",
        [
            {
                "axis_id": "sae_00007",
                "method": "sae",
                "feature_index": 7,
                "stats": {"is_structural_noise": False, "coherence_score": 5.1},
                "half_a": {"high": flagged_row["top_examples"], "low": flagged_row["bottom_examples"], "doc_ids": ["d1"]},
                "half_b": {"high": [], "low": [], "neutral_low_pool": [], "doc_ids": []},
            }
        ],
    )

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        reply = {
            "axis_id": "sae_00007",
            "identity": "causal interrogative opener",
            "pre_state": "Start of question or prompt.",
            "transition_effect": "Sets causal-explanation question flag for downstream answer generation.",
            "violating_continuation": "Why blue sky the is.",
            "role_estimate": "indirect_kv_state_writer",
            "confidence": "high",
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(reply)}}],
                "usage": {"prompt_tokens": 180, "completion_tokens": 60, "total_tokens": 240},
            },
        )

    cfg = ScoutConfig(
        api_base="http://mock.local/v1",
        api_model="mock-llm",
        out_dir=str(tmp_path),
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as hc, LocalLLMClient(cfg, http_client=hc) as llm:
        m = run_functional_label(cfg, use_logit_lens=False, client=llm)
        assert m["n_processed"] == 1
        assert m["n_parse_errors"] == 0
        assert calls["n"] == 1

        # Second run should hit cache with zero fresh HTTP calls.
        m2 = run_functional_label(cfg, use_logit_lens=False, client=llm)
        assert calls["n"] == 1
        assert m2["token_usage"]["cache_hits"] == 1

    # Verify non-destructive persistence in all 3 metadata files!
    flagged_after = read_jsonl(tmp_path / "flagged_unnameable.jsonl")[0]
    assert flagged_after["attempted_label"] == "UNNAMEABLE"
    assert flagged_after["functional_pass"]["identity"] == "causal interrogative opener"
    assert flagged_after["functional_pass"]["role_estimate"] == "indirect_kv_state_writer"

    label_after = read_jsonl(stage3 / "labels.jsonl")[0]
    assert label_after["label"] == "UNNAMEABLE"
    assert label_after["is_unnameable"] is True
    assert label_after["functional_pass"]["confidence"] == "high"

    axis_after = read_jsonl(stage2 / "axes.jsonl")[0]
    assert axis_after["functional_pass"]["axis_id"] == "sae_00007"


def test_kl_and_deltas_math_and_markdown_rendering():
    class _DummyTok:
        def decode(self, ids, skip_special_tokens=False):
            return {0: " The", 1: " Because", 2: "\n"}[ids[0]]

    base = np.array([5.0, 4.0, 1.0], dtype=np.float32)
    same = _compute_kl_and_deltas(base, base, [0, 1, 2], _DummyTok())
    assert same["kl_divergence"] == 0.0
    assert same["top1_prob_delta"] == 0.0

    perturbed = np.array([3.0, 5.0, 1.0], dtype=np.float32)
    diff = _compute_kl_and_deltas(base, perturbed, [0, 1, 2], _DummyTok())
    assert diff["kl_divergence"] > 0.1
    assert diff["top1_prob_delta"] < 0.0
    assert diff["biggest_drop"]["token_str"] == " The"
    assert diff["biggest_rise"]["token_str"] == " Because"

    md = render_trace_markdown(
        {
            "prompt": "Why is the sky blue?",
            "model": "Qwen/Qwen2.5-0.5B",
            "target_layer": 12,
            "checkpoint_layers": [6, 12, 18],
            "n_known_axes": 1,
            "n_verified_axes": 1,
            "n_functional_axes": 0,
            "tokens": [
                {
                    "pos": 0,
                    "token_id": 1,
                    "token_str": "Why",
                    "top_known_axes": [
                        {
                            "axis_id": "sae_00007",
                            "activation": 2.1,
                            "identity": "causal opener",
                            "role_estimate": "indirect_kv_state_writer",
                            "transition_effect": "sets explanation mode",
                        }
                    ],
                }
            ],
            "final_top15_predictions": [{"rank": 1, "token_id": 0, "token_str": " The", "prob": 0.5, "logit": 5.0}],
            "dla_contributions": [],
            "top_dla_boosters": [],
            "top_dla_suppressors": [],
            "kv_ablations": [],
            "high_firing_unlabeled_axis_ids": ["sae_03173"],
        }
    )
    assert "Why is the sky blue?" in md
    assert "sae_00007" in md
    assert "sae_03173" in md


def test_sink_masking_in_markdown_and_prefix_tokenization_and_contrast():
    from axis_scout.contrast_prompts import _compute_position_contrast
    from axis_scout.trace_prompt import _tokenize_with_optional_prefix

    class _MockTok:
        bos_token_id = None
        eos_token_id = 151643

        def encode(self, text, add_special_tokens=False):
            if text == "\n":
                return [198]
            return [10, 20]

        def decode(self, ids, skip_special_tokens=False):
            return {151643: "<|endoftext|>", 198: "\n", 10: "Why", 20: " is"}[ids[0]]

    tok = _MockTok()
    ids_bos, strs_bos, npref_bos, desc_bos = _tokenize_with_optional_prefix(tok, "Why is", prepend_bos=True)
    assert ids_bos == [151643, 10, 20]
    assert strs_bos[0] == "<|endoftext|>"
    assert npref_bos == 1
    assert "eos_fallback" in (desc_bos or "")

    ids_nl, strs_nl, npref_nl, _ = _tokenize_with_optional_prefix(tok, "Why is", prepend_newline=True)
    assert ids_nl == [198, 10, 20]
    assert strs_nl[0] == "\n"
    assert npref_nl == 1

    # Verify sink token is masked out of rendered summary tables while note is printed.
    md = render_trace_markdown(
        {
            "prompt": "Why is",
            "model": "Qwen/Qwen2.5-0.5B",
            "target_layer": 12,
            "checkpoint_layers": [6, 12, 18],
            "n_known_axes": 2,
            "n_verified_axes": 2,
            "n_functional_axes": 0,
            "tokens": [
                {
                    "pos": 0,
                    "token_id": 10,
                    "token_str": "Why",
                    "residual_l2_norm": 1779.1,
                    "is_attention_sink": True,
                    "top_known_axes": [
                        {
                            "axis_id": "sae_SINK_ONLY",
                            "activation": 128.0,
                            "identity": "sink artifact",
                            "role_estimate": "static",
                            "transition_effect": "sink",
                        }
                    ],
                },
                {
                    "pos": 1,
                    "token_id": 20,
                    "token_str": " is",
                    "residual_l2_norm": 17.3,
                    "is_attention_sink": False,
                    "top_known_axes": [
                        {
                            "axis_id": "sae_CLEAN",
                            "activation": 1.2,
                            "identity": "copula verb",
                            "role_estimate": "static:surface_syntax",
                            "transition_effect": "copula",
                        }
                    ],
                },
            ],
            "final_top15_predictions": [{"rank": 1, "token_id": 0, "token_str": " the", "prob": 0.5, "logit": 5.0}],
            "dla_contributions": [],
            "top_dla_boosters": [],
            "top_dla_suppressors": [],
            "kv_ablations": [],
            "high_firing_unlabeled_axis_ids": [],
        }
    )
    assert "Attention-Sink Mask" in md
    assert "sae_SINK_ONLY" not in md
    assert "sae_CLEAN" in md

    # Verify shared vs A-specific vs B-specific contrastive scoring.
    known = [
        {"axis_id": "sae_0", "feature_index": 0, "identity": "shared_why", "role_estimate": "r", "transition_effect": "t"},
        {"axis_id": "sae_1", "feature_index": 1, "identity": "sky_only", "role_estimate": "r", "transition_effect": "t"},
        {"axis_id": "sae_2", "feature_index": 2, "identity": "grass_only", "role_estimate": "r", "transition_effect": "t"},
    ]
    res = _compute_position_contrast(
        pos_a=3,
        pos_b=3,
        tok_a=" sky",
        tok_b=" grass",
        row_a=np.array([2.0, 1.8, 0.1], dtype=np.float32),
        row_b=np.array([1.9, 0.0, 2.2], dtype=np.float32),
        known_axes=known,
    )
    assert res["shared"][0]["axis_id"] == "sae_0"
    assert res["prompt_a_specific"][0]["axis_id"] == "sae_1"
    assert res["prompt_b_specific"][0]["axis_id"] == "sae_2"
