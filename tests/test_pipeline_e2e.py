"""End-to-end integration tests for Stages 2->5, CLI, dry-run --max-axes, and optional PyTorch SAE."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import numpy as np
import pytest

from axis_scout.cli import main as cli_main
from axis_scout.config import ScoutConfig
from axis_scout.extract import run_extract
from axis_scout.io_utils import ensure_dir, read_jsonl, write_json_atomic, write_jsonl_atomic
from axis_scout.label import run_label
from axis_scout.llm_client import LocalLLMClient
from axis_scout.report import run_report
from axis_scout.verify import run_verify


def _build_synthetic_stage1(out_dir: Path) -> None:
    """Create Stage 1 .npz activations + metadata with 4 distinct ground-truth latent factors:
      - Factor 0: Verifiable semantic axis (CLINICAL_TAG across 24 distinct docs)
      - Factor 1: High-coherence UNNAMEABLE axis (MYSTERY_A_TAG across 24 distinct docs)
      - Factor 2: High-coherence failed-verification axis (MYSTERY_B_TAG across 24 distinct docs)
      - Factor 3: Positional structural-noise axis (strictly proportional to token_pos)
    """
    stage1 = ensure_dir(out_dir / "stage1_collect")
    rng = np.random.default_rng(101)

    n_docs = 96
    toks_per_doc = 4
    n_samples = n_docs * toks_per_doc
    hidden_dim = 12

    # Orthogonal unit directions for the 4 synthetic factors.
    q, _ = np.linalg.qr(rng.normal(size=(hidden_dim, hidden_dim)))
    v_clinical = q[:, 0]
    v_unnameable = q[:, 1]
    v_fail_verif = q[:, 2]
    v_position = q[:, 3]

    words_clinical = [
        "triage", "dosage", "biopsy", "prognosis", "remission", "sutures", "infusion", "lesion",
        "clinical", "symptom", "anemia", "protocol", "cardiac", "pulmonary", "renal", "arterial",
        "chronic", "acute", "vaccine", "therapy", "diagnosis", "pathology", "serum", "marrow",
    ]
    words_mystery_a = [
        "cobalt", "drift", "amber", "lattice", "echo", "prism", "spindle", "hollow",
        "cinder", "velvet", "marble", "cedar", "quartz", "copper", "thistle", "lichen",
        "lantern", "harbor", "pebble", "canyon", "glacier", "willow", "bellows", "plume",
    ]
    words_mystery_b = [
        "margin", "clause", "ballast", "pivot", "fulcrum", "ledger", "tether", "beacon",
        "relay", "conduit", "strata", "vector", "cipher", "anchor", "canopy", "quarry",
        "kiln", "silo", "gantry", "chassis", "ratchet", "piston", "baffle", "nozzle",
    ]
    words_neutral = [
        "morning", "window", "notebook", "street", "coffee", "letter", "garden", "bridge",
        "market", "jacket", "shadow", "pocket", "station", "kitchen", "library", "blanket",
    ]

    acts = rng.normal(0.0, 0.15, size=(n_samples, hidden_dim)).astype(np.float32)
    tok_pos = np.zeros(n_samples, dtype=np.int64)
    rel_pos = np.zeros(n_samples, dtype=np.float32)
    metadata: list[dict] = []

    idx = 0
    for d in range(n_docs):
        for p in range(toks_per_doc):
            pos = p + 1
            tok_pos[idx] = pos
            rel_pos[idx] = pos / float(toks_per_doc)

            # Strong positional signal on v_position across ALL samples.
            acts[idx] += float(pos * 2.5) * v_position

            # Assign sparse high-kurtosis spikes on one token per doc for first 3 groups of 24 docs.
            if d < 24 and p == (d % toks_per_doc):
                word = words_clinical[d]
                acts[idx] += (18.0 + rng.uniform(0.0, 2.0)) * v_clinical
                ctx = f"Hospital chart {d} notes [CLINICAL_SIGNAL] regarding [[{word}]] during rounds."
            elif 24 <= d < 48 and p == (d % toks_per_doc):
                word = words_mystery_a[d - 24]
                acts[idx] += (16.0 + rng.uniform(0.0, 2.0)) * v_unnameable
                ctx = f"Archive entry {d} contains [MYSTERY_UNNAMEABLE] around [[{word}]] unexpectedly."
            elif 48 <= d < 72 and p == (d % toks_per_doc):
                word = words_mystery_b[d - 48]
                acts[idx] += (14.0 + rng.uniform(0.0, 2.0)) * v_fail_verif
                ctx = f"Field log {d} shows [MYSTERY_FALSE_HYP] near [[{word}]] in passage."
            else:
                word = words_neutral[(d + p) % len(words_neutral)]
                ctx = f"Ordinary paragraph {d} mentions [[{word}]] casually in everyday prose."

            metadata.append(
                {
                    "doc_id": f"doc_{d:03d}",
                    "source": "synth",
                    "token_id": idx + 100,
                    "token_str": f" {word}",
                    "token_pos": pos,
                    "seq_len": toks_per_doc + 1,
                    "rel_pos": float(rel_pos[idx]),
                    "context": ctx.replace("[[", "").replace("]]", ""),
                    "marked_context": ctx,
                }
            )
            idx += 1

    np.savez(
        stage1 / "activations.npz",
        activations=acts,
        token_pos=tok_pos,
        rel_pos=rel_pos,
    )
    write_jsonl_atomic(stage1 / "metadata.jsonl", metadata)
    write_json_atomic(
        stage1 / "manifest.json",
        {
            "stage": "collect",
            "status": "complete",
            "model": "synthetic-test-model",
            "target_layer": 6,
            "n_samples": n_samples,
            "hidden_dim": hidden_dim,
        },
    )


def _make_mock_llm_transport() -> tuple[httpx.MockTransport, dict[str, int]]:
    stats = {"label_calls": 0, "verify_calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_prompt = body["messages"][-1]["content"]

        # Stage 3: Label prompt
        if "HIGH-ACTIVATING CONTEXTS" in user_prompt:
            stats["label_calls"] += 1
            if "[CLINICAL_SIGNAL]" in user_prompt:
                reply = {
                    "label": "Clinical medical terminology",
                    "description": "Activates on hospital and medical clinical vocabulary.",
                    "category": "semantic",
                }
            elif "[MYSTERY_UNNAMEABLE]" in user_prompt:
                reply = {
                    "label": "UNNAMEABLE",
                    "description": "No coherent linguistic category found.",
                    "category": "unnameable",
                }
            elif "[MYSTERY_FALSE_HYP]" in user_prompt:
                reply = {
                    "label": "Overfitted bogus hypothesis",
                    "description": "Claims to detect unrelated weather metaphors.",
                    "category": "pragmatic",
                }
            else:
                reply = {
                    "label": "UNNAMEABLE",
                    "description": "Background noise component.",
                    "category": "unnameable",
                }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(reply)}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230},
                },
            )

        # Stage 4: Blind Verify prompt
        stats["verify_calls"] += 1
        preds: dict[str, str] = {}
        item_lines = re.findall(r"^(\d+)\.\s+(.*)$", user_prompt, flags=re.MULTILINE)
        is_clinical = "Clinical medical terminology" in user_prompt
        for num_str, text in item_lines:
            if is_clinical:
                preds[num_str] = "HIGH" if "[CLINICAL_SIGNAL]" in text else "LOW"
            else:
                # Bogus hypothesis predicts all LOW -> 0.50 balanced accuracy (fails < 0.75).
                preds[num_str] = "LOW"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"predictions": preds})}}],
                "usage": {"prompt_tokens": 180, "completion_tokens": 40, "total_tokens": 220},
            },
        )

    return httpx.MockTransport(handler), stats


def test_end_to_end_pipeline_triage_and_cache_reuse(tmp_path: Path):
    _build_synthetic_stage1(tmp_path)

    cfg = ScoutConfig(
        method="svd",
        svd_components=6,
        api_base="http://mock.local/v1",
        api_model="local-qwen",
        out_dir=str(tmp_path),
        verify_threshold=0.75,
        min_coherence_score=2.0,
        min_kurtosis=3.0,
        min_unique_docs_top30=5,
        seed=42,
    )

    # Stage 2: Extract (SVD)
    m2 = run_extract(cfg)
    assert m2["status"] == "complete"
    assert m2["n_structural_noise"] >= 1  # Positional axis filtered out!
    assert m2["n_non_structural_axes"] >= 3

    transport, call_stats = _make_mock_llm_transport()
    with httpx.Client(transport=transport) as hc:
        # Dry-run first with --max-axes 2
        cfg_dry = ScoutConfig(**{**cfg.to_dict(), "max_axes": 2})
        with LocalLLMClient(cfg_dry, http_client=hc) as llm:
            m3_dry = run_label(cfg_dry, client=llm)
        assert m3_dry["n_labeled_axes"] == 2
        assert call_stats["label_calls"] == 2

        # Full sweep: reuses cached first 2 axes, only calls API for remaining non-structural axes!
        with LocalLLMClient(cfg, http_client=hc) as llm:
            m3_full = run_label(cfg, client=llm)
            m4_full = run_verify(cfg, client=llm)

        assert m3_full["n_labeled_axes"] == m2["n_non_structural_axes"]
        assert m3_full["token_usage"]["cache_hits"] == 2
        assert call_stats["label_calls"] == m2["n_non_structural_axes"]  # Zero duplicate calls!
        assert m4_full["n_passed_verification"] == 1

    # Stage 5: Triage & Report
    m5 = run_report(cfg)
    assert m5["counts"]["verified"] == 1
    assert m5["counts"]["flagged_unnameable"] == 2  # 1 llm_unnameable + 1 failed_half_b_verification
    assert m5["counts"]["structural_noise"] >= 1

    verified = read_jsonl(tmp_path / "labeled_verified.jsonl")
    flagged = read_jsonl(tmp_path / "flagged_unnameable.jsonl")
    noise = read_jsonl(tmp_path / "structural_noise.jsonl")
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")

    assert verified[0]["label"] == "Clinical medical terminology"
    assert verified[0]["verification_metrics"]["balanced_accuracy"] == 1.0
    assert verified[0]["verification_metrics"]["cohens_kappa"] == 1.0

    flag_reasons = {r["flag_reason"] for r in flagged}
    assert flag_reasons == {"llm_unnameable", "failed_half_b_verification"}
    assert all(len(r["top_examples"]) >= 10 for r in flagged)

    assert any(any("position_corr" in rs for rs in r["structural_noise_reasons"]) for r in noise)

    assert "## Top 15 Verified Axes" in summary
    assert "## Top 15 Flagged High-Coherence Unnameable Axes" in summary
    assert "Clinical medical terminology" in summary
    assert "Token Usage by Stage" in summary

    # Verify CLI `report` subcommand runs cleanly end-to-end as well.
    rc = cli_main(["report", "--out-dir", str(tmp_path), "--api-model", "local-qwen"])
    assert rc == 0


def test_sae_training_if_torch_available():
    torch = pytest.importorskip("torch")
    from axis_scout.sae import train_sae

    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=(128, 8)).astype(np.float32)
    model, latents, log = train_sae(
        x_centered=x,
        expansion_factor=4,
        l1_coeff=1e-3,
        topk=4,
        tied=False,
        epochs=3,
        batch_size=32,
        device_pref="cpu",
    )
    assert latents.shape == (128, 32)
    assert np.all(latents >= 0.0)
    # Top-K=4 means at most 4 active latents per row
    assert int(np.max(np.sum(latents > 0, axis=1))) <= 4
    assert model.decoder_directions().shape == (32, 8)
    assert len(log["history"]) == 3
