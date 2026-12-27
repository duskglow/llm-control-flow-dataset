"""Tests for configuration loading, corpus ingestion, and Stage 1 helpers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from axis_scout.collect import (
    build_marked_context,
    resolve_model_source,
    resolve_target_layer,
    select_token_positions,
)
from axis_scout.config import load_config
from axis_scout.corpus import load_corpus, split_text_into_chunks


def test_example_config_loads_and_cli_overrides_apply():
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(
        config_path=repo_root / "config.example.yaml",
        overrides={"method": "svd", "max_axes": 20, "out_dir": "./custom_out"},
    )
    assert cfg.method == "svd"
    assert cfg.max_axes == 20
    assert cfg.out_dir == "./custom_out"
    assert cfg.model == "Qwen/Qwen2.5-0.5B"
    assert cfg.layer is None


def test_config_validation_rejects_bad_values(tmp_path: Path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("not_a_real_key: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(bad_yaml)

    with pytest.raises(ValueError, match="Unsupported method"):
        load_config(overrides={"method": "ica"})

    with pytest.raises(ValueError, match="min_firing_rate"):
        load_config(overrides={"min_firing_rate": 0.5, "max_firing_rate": 0.4})


def test_corpus_directory_dedup_and_stratified_sampling(tmp_path: Path):
    # Create two genres with overlapping duplicate paragraph.
    dup = "This exact paragraph appears twice across files to verify strict deduplication works cleanly everywhere."
    f1 = tmp_path / "fiction.txt"
    f1.write_text(
        "\n\n".join(
            [dup]
            + [
                f"Fiction paragraph number {i} describes a quiet harbor under pale winter clouds and distant bells."
                for i in range(15)
            ]
        ),
        encoding="utf-8",
    )

    f2 = tmp_path / "tech.jsonl"
    rows = [{"id": "dup_copy", "text": dup, "source": "tech"}] + [
        {
            "id": f"tech_{i}",
            "text": f"Technical note {i} explains how sparse autoencoders decompose polysemantic activations into monosemantic features.",
            "source": "tech",
        }
        for i in range(15)
    ]
    f2.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    chunks = load_corpus(tmp_path, max_chunks=12, min_chunk_chars=50, seed=7)
    assert len(chunks) == 12
    # Stratified sampling should balance fiction and tech (6 each).
    sources = [c.source for c in chunks]
    assert sources.count("fiction.txt") == 6
    assert sources.count("tech") == 6
    # Deduplicated: normalized texts are all unique.
    norm_texts = {" ".join(c.text.split()).lower() for c in chunks}
    assert len(norm_texts) == 12


def test_split_long_paragraph_into_sentence_chunks():
    long_para = " ".join(
        f"Sentence {i} contains enough characters to exercise sentence-aware chunk splitting nicely."
        for i in range(25)
    )
    chunks = split_text_into_chunks(long_para, min_chars=80, max_chars=400)
    assert len(chunks) >= 4
    assert all(80 <= len(c) <= 400 for c in chunks)


def test_resolve_target_layer_and_model_source(tmp_path: Path):
    cfg = SimpleNamespace(num_hidden_layers=24)
    assert resolve_target_layer(cfg, None) == 12
    assert resolve_target_layer(cfg, 5) == 5
    assert resolve_target_layer(cfg, -1) == 23
    with pytest.raises(ValueError):
        resolve_target_layer(cfg, 24)

    sf = tmp_path / "model.safetensors"
    sf.write_bytes(b"dummy")
    assert resolve_model_source(str(sf)) == str(tmp_path)


def test_select_token_positions_and_exact_context_marking():
    tokens = ["<bos>", "The", " cat", " sat", ",", " then", " ran", ".", "<eos>"]
    special = [True, False, False, False, False, False, False, False, True]

    pos_nt = select_token_positions(tokens, special, strategy="non_trivial", tokens_per_doc=10)
    assert 0 not in pos_nt and 8 not in pos_nt
    assert 4 not in pos_nt and 7 not in pos_nt  # punctuation skipped by non_trivial

    pos_cf = select_token_positions(tokens, special, strategy="clause_final", tokens_per_doc=10)
    assert 3 in pos_cf or 4 in pos_cf  # around comma
    assert 7 in pos_cf  # sentence end

    text = "cat chased another cat across the yard"
    # Mark specifically the SECOND "cat" using exact offsets, including leading space offset.
    second_start = text.rfind("cat")
    marked = build_marked_context(text, second_start - 1, second_start + 3, " cat")
    assert marked == "cat chased another [[cat]] across the yard"
