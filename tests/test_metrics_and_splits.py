"""Tests for structural-noise filtering, coherence stats, verification metrics, and doc-grouped splits."""

from __future__ import annotations

import numpy as np

from axis_scout.config import ScoutConfig
from axis_scout.extract import build_document_grouped_split
from axis_scout.metrics import compute_axis_diagnostics, compute_verification_metrics
from axis_scout.verify import build_half_b_quiz


def _make_metadata(n_docs: int = 40, tokens_per_doc: int = 4) -> tuple[list[dict], np.ndarray, np.ndarray]:
    vocab = [
        "river", "storm", "ledger", "engine", "verdict", "meadow", "signal", "canvas",
        "harbor", "orbit", "timber", "cipher", "beacon", "quarry", "velvet", "copper",
        "glacier", "orchard", "furnace", "compass", "lantern", "bastion", "corridor", "anchor",
    ]
    rows: list[dict] = []
    tok_pos: list[int] = []
    rel_pos: list[float] = []
    for d in range(n_docs):
        for p in range(tokens_per_doc):
            word = vocab[(d * tokens_per_doc + p) % len(vocab)]
            rows.append(
                {
                    "doc_id": f"doc_{d:03d}",
                    "source": "synth",
                    "token_str": f" {word}",
                    "token_pos": p + 1,
                    "rel_pos": (p + 1) / float(tokens_per_doc),
                    "marked_context": f"Document {d} talks about [[{word}]] at position {p + 1}.",
                }
            )
            tok_pos.append(p + 1)
            rel_pos.append((p + 1) / float(tokens_per_doc))
    return rows, np.array(tok_pos, dtype=np.int64), np.array(rel_pos, dtype=np.float32)


def test_structural_noise_detects_position_whitespace_punct_and_token_identity():
    cfg = ScoutConfig()
    meta, tok_pos, rel_pos = _make_metadata(n_docs=50, tokens_per_doc=6)
    n = len(meta)

    # 1. Pure positional axis (|r| > 0.6)
    pos_acts = tok_pos.astype(np.float64) + np.random.default_rng(0).normal(0, 0.05, size=n)
    diag_pos = compute_axis_diagnostics(pos_acts, tok_pos, rel_pos, meta, cfg, method="svd")
    assert diag_pos["is_structural_noise"] is True
    assert any(r.startswith("position_corr:") for r in diag_pos["structural_noise_reasons"])

    # 2. Punctuation-dominated top-20
    meta_punct = [dict(r) for r in meta]
    punct_acts = np.zeros(n, dtype=np.float64)
    for i in range(20):
        meta_punct[i * 5]["token_str"] = "," if i % 2 == 0 else "."
        punct_acts[i * 5] = 10.0 + i * 0.1
    diag_punct = compute_axis_diagnostics(punct_acts, tok_pos, rel_pos, meta_punct, cfg, method="sae")
    assert diag_punct["is_structural_noise"] is True
    assert any("punctuation_dom" in r for r in diag_punct["structural_noise_reasons"])

    # 3. Whitespace-dominated top-20
    meta_ws = [dict(r) for r in meta]
    ws_acts = np.zeros(n, dtype=np.float64)
    for i in range(20):
        meta_ws[i * 4]["token_str"] = "\n\n" if i % 2 == 0 else "   "
        ws_acts[i * 4] = 8.0
    diag_ws = compute_axis_diagnostics(ws_acts, tok_pos, rel_pos, meta_ws, cfg, method="sae")
    assert diag_ws["is_structural_noise"] is True
    assert any("whitespace_dom" in r for r in diag_ws["structural_noise_reasons"])

    # 4. Token-identity dominated top-20 ("however" repeated)
    meta_id = [dict(r) for r in meta]
    id_acts = np.zeros(n, dtype=np.float64)
    for i in range(20):
        meta_id[i * 3]["token_str"] = " However"
        id_acts[i * 3] = 7.0
    diag_id = compute_axis_diagnostics(id_acts, tok_pos, rel_pos, meta_id, cfg, method="sae")
    assert diag_id["is_structural_noise"] is True
    assert any("token_identity" in r for r in diag_id["structural_noise_reasons"])

    # 5. Clean, sparse, diverse semantic axis should NOT be tagged as structural noise
    rng = np.random.default_rng(123)
    clean_acts = np.zeros(n, dtype=np.float64)
    # Activate strongly on 24 different documents across varied positions & tokens
    for d in range(24):
        idx = d * 6 + (d % 6)
        clean_acts[idx] = 6.0 + rng.uniform(0.0, 2.0)
    diag_clean = compute_axis_diagnostics(clean_acts, tok_pos, rel_pos, meta, cfg, method="sae")
    assert diag_clean["is_structural_noise"] is False
    assert diag_clean["kurtosis"] > 5.0
    assert diag_clean["unique_docs_top30"] >= 20
    assert diag_clean["coherence_score"] > 3.0
    assert np.isfinite(diag_clean["top_vs_median_ratio"])
    assert diag_clean["median_was_zero"] is True


def test_document_grouped_split_and_quiz_have_zero_doc_leakage():
    meta, _, _ = _make_metadata(n_docs=40, tokens_per_doc=5)
    rng = np.random.default_rng(7)
    scores = rng.normal(0.0, 0.2, size=len(meta))
    # Give first 20 docs high activations across multiple tokens in each doc
    for d in range(20):
        for p in range(5):
            scores[d * 5 + p] = 5.0 + d * 0.2 + p * 0.05

    split = build_document_grouped_split(scores, meta, top_k=20, bottom_k=10, neutral_pool_size=16, seed=42)
    a_docs = set(split["half_a"]["doc_ids"])
    b_docs = set(split["half_b"]["doc_ids"])

    assert len(split["half_a"]["high"]) == 10
    assert len(split["half_b"]["high"]) == 10
    assert len(split["half_a"]["low"]) == 5
    assert len(split["half_b"]["low"]) == 5
    # Strict zero document overlap!
    assert a_docs.isdisjoint(b_docs)

    axis_rec = {"axis_id": "sae_00001", "half_a": split["half_a"], "half_b": split["half_b"]}
    quiz = build_half_b_quiz(axis_rec, n_high=6, n_low=6, seed=42)
    assert len(quiz) == 12
    assert sum(it["ground_truth"] for it in quiz) == 6
    # No quiz document may appear in Half A, and no activation score is exposed
    quiz_docs = {it["doc_id"] for it in quiz}
    assert quiz_docs.isdisjoint(a_docs)
    assert all("activation" not in it for it in quiz)


def test_verification_metrics_exact_and_missing_penalty():
    y_true = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    m_perfect = compute_verification_metrics(y_true, y_true)
    assert m_perfect["accuracy"] == 1.0
    assert m_perfect["balanced_accuracy"] == 1.0
    assert m_perfect["f1"] == 1.0
    assert m_perfect["cohens_kappa"] == 1.0

    # Chance / constant all-HIGH prediction
    m_all_high = compute_verification_metrics(y_true, [1] * 12)
    assert m_all_high["accuracy"] == 0.5
    assert m_all_high["balanced_accuracy"] == 0.5
    assert m_all_high["cohens_kappa"] == 0.0

    # Missing predictions penalized as wrong
    m_missing = compute_verification_metrics([1, 0, 1, 0], [1, 0, None, None])
    assert m_missing["n_answered"] == 2
    assert m_missing["accuracy"] == 0.5
    assert m_missing["balanced_accuracy"] == 0.5
