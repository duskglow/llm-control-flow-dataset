"""Stage 2: Mean-centering, SAE/SVD decomposition, structural-noise filtering, and doc-grouped splits."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from axis_scout.config import ScoutConfig
from axis_scout.io_utils import (
    ensure_dir,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_json_atomic,
    write_jsonl_atomic,
)
from axis_scout.metrics import compute_axis_diagnostics, skewness

logger = logging.getLogger(__name__)


def _load_stage1_data(stage1_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Load Stage 1 activations (.pt or .npz) and metadata.jsonl."""
    meta_path = stage1_dir / "metadata.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Stage 1 metadata not found: {meta_path}. Run `axis_scout collect` first.")
    metadata = read_jsonl(meta_path)

    pt_path = stage1_dir / "activations.pt"
    npz_path = stage1_dir / "activations.npz"

    if pt_path.exists():
        import torch

        bundle = torch.load(pt_path, map_location="cpu", weights_only=True)
        acts = bundle["activations"].to(dtype=torch.float32).numpy()
        token_pos = bundle["token_pos"].numpy().astype(np.int64)
        rel_pos = bundle["rel_pos"].numpy().astype(np.float32)
    elif npz_path.exists():
        bundle = np.load(npz_path)
        acts = bundle["activations"].astype(np.float32)
        token_pos = bundle["token_pos"].astype(np.int64)
        rel_pos = bundle["rel_pos"].astype(np.float32)
    else:
        raise FileNotFoundError(
            f"Stage 1 activations not found at {pt_path} (or {npz_path}). Run `axis_scout collect` first."
        )

    if acts.shape[0] != len(metadata):
        raise ValueError(
            f"Activation count ({acts.shape[0]}) does not match metadata rows ({len(metadata)})."
        )
    return acts, token_pos, rel_pos, metadata


def _format_example(idx: int, score: float, metadata: Sequence[dict[str, Any]]) -> dict[str, Any]:
    row = metadata[idx]
    return {
        "sample_idx": int(idx),
        "doc_id": str(row.get("doc_id", f"row_{idx}")),
        "source": str(row.get("source", "")),
        "token_str": str(row.get("token_str", "")),
        "token_pos": int(row.get("token_pos", 0)),
        "rel_pos": float(row.get("rel_pos", 0.0)),
        "activation": round(float(score), 6),
        "marked_context": str(row.get("marked_context") or row.get("context", "")),
    }


def build_document_grouped_split(
    axis_scores: np.ndarray,
    metadata: Sequence[dict[str, Any]],
    top_k: int = 20,
    bottom_k: int = 10,
    neutral_pool_size: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a strict document-grouped 50/50 Half A / Half B split with zero doc_id overlap.

    - Selects up to ``top_k`` distinct documents by peak token activation, interleaving
      even ranks -> Half A (10 highs) and odd ranks -> Half B (10 highs) for balanced
      activation distributions.
    - Selects up to ``bottom_k`` distinct remaining documents by minimum activation,
      interleaving into Half A (5 lows) and Half B (5 lows).
    - Builds a Half B neutral/low distractor pool from documents strictly disjoint from
      ALL Half A documents and ALL Half B high documents.
    """
    scores = np.asarray(axis_scores, dtype=np.float64)
    n = scores.size

    # Group token indices by doc_id, recording each document's peak and trough tokens.
    doc_best_high: dict[str, tuple[float, int]] = {}
    doc_best_low: dict[str, tuple[float, int]] = {}
    doc_median_rep: dict[str, list[tuple[float, int]]] = {}

    for idx in range(n):
        doc_id = str(metadata[idx].get("doc_id", f"row_{idx}"))
        val = float(scores[idx])
        if doc_id not in doc_best_high or val > doc_best_high[doc_id][0]:
            doc_best_high[doc_id] = (val, idx)
        if doc_id not in doc_best_low or val < doc_best_low[doc_id][0]:
            doc_best_low[doc_id] = (val, idx)
        doc_median_rep.setdefault(doc_id, []).append((val, idx))

    # Rank distinct documents descending by peak activation.
    ranked_high_docs = sorted(
        doc_best_high.items(),
        key=lambda kv: (-kv[1][0], kv[0]),
    )

    n_docs = len(ranked_high_docs)
    # Keep enough documents for both top highs and low/neutral distractors on tiny corpora.
    eff_top = min(top_k, max(2, (n_docs * 2) // 3)) if n_docs >= 4 else n_docs
    # Make eff_top even when >= 2 so Half A and Half B match sizes.
    if eff_top >= 2 and eff_top % 2 == 1:
        eff_top -= 1

    top_docs = ranked_high_docs[:eff_top]
    half_a_high_docs = top_docs[0::2]
    half_b_high_docs = top_docs[1::2]

    used_high_doc_ids = {d for d, _ in top_docs}
    half_a_doc_ids = {d for d, _ in half_a_high_docs}
    half_b_doc_ids = {d for d, _ in half_b_high_docs}

    # Remaining documents for bottom examples and neutral/low quiz distractors.
    remaining_low_docs = sorted(
        [(d, doc_best_low[d]) for d in doc_best_low if d not in used_high_doc_ids],
        key=lambda kv: (kv[1][0], kv[0]),
    )
    eff_bottom = min(bottom_k, len(remaining_low_docs))
    if eff_bottom >= 2 and eff_bottom % 2 == 1:
        eff_bottom -= 1

    bottom_docs = remaining_low_docs[:eff_bottom]
    half_a_low_docs = bottom_docs[0::2]
    half_b_low_docs = bottom_docs[1::2]

    half_a_doc_ids.update(d for d, _ in half_a_low_docs)
    half_b_doc_ids.update(d for d, _ in half_b_low_docs)

    # Build Half B neutral/low distractor pool strictly disjoint from Half A & Half B highs.
    rng = np.random.default_rng(seed)
    eligible_neutral_docs = [
        d for d in doc_best_low
        if d not in half_a_doc_ids and d not in {x for x, _ in half_b_high_docs}
    ]
    # Prefer documents whose peak activation is low/neutral (bottom 70% of remaining docs).
    eligible_neutral_docs.sort(key=lambda d: (doc_best_high[d][0], d))
    cutoff = max(neutral_pool_size, int(len(eligible_neutral_docs) * 0.70))
    candidate_pool = eligible_neutral_docs[:cutoff]

    if len(candidate_pool) > neutral_pool_size:
        chosen_pos = rng.choice(len(candidate_pool), size=neutral_pool_size, replace=False)
        chosen_neutral_docs = [candidate_pool[int(p)] for p in sorted(chosen_pos)]
    else:
        chosen_neutral_docs = candidate_pool

    half_b_neutral_examples: list[dict[str, Any]] = []
    for d in chosen_neutral_docs:
        # Pick a representative neutral/low token from that document.
        val, idx = doc_best_low[d]
        half_b_neutral_examples.append(_format_example(idx, val, metadata))
        half_b_doc_ids.add(d)

    # Hard invariant: zero document leakage between Half A and Half B.
    overlap = half_a_doc_ids.intersection(half_b_doc_ids)
    if overlap:
        raise RuntimeError(f"Document leakage detected between Half A and Half B: {sorted(overlap)[:5]}")

    half_a_high = [_format_example(idx, val, metadata) for _, (val, idx) in half_a_high_docs]
    half_a_low = [_format_example(idx, val, metadata) for _, (val, idx) in half_a_low_docs]
    half_b_high = [_format_example(idx, val, metadata) for _, (val, idx) in half_b_high_docs]
    half_b_low = [_format_example(idx, val, metadata) for _, (val, idx) in half_b_low_docs]

    return {
        "half_a": {
            "high": half_a_high,
            "low": half_a_low,
            "doc_ids": sorted(half_a_doc_ids),
        },
        "half_b": {
            "high": half_b_high,
            "low": half_b_low,
            "neutral_low_pool": half_b_neutral_examples,
            "doc_ids": sorted(half_b_doc_ids),
        },
    }


def _decompose_svd(
    x_centered: np.ndarray,
    n_components: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute top-K principal components and orient each direction to positive skewness."""
    n_samples, hidden_dim = x_centered.shape
    k = min(n_components, max(1, n_samples - 1), hidden_dim)

    try:
        from sklearn.decomposition import TruncatedSVD

        svd = TruncatedSVD(n_components=k, random_state=seed)
        scores = svd.fit_transform(x_centered).astype(np.float32)
        components = svd.components_.astype(np.float32)
        explained = svd.explained_variance_ratio_.astype(np.float32)
        backend = "sklearn.TruncatedSVD"
    except ImportError:
        logger.warning("scikit-learn not installed; falling back to numpy.linalg.svd.")
        u, s, vt = np.linalg.svd(x_centered.astype(np.float64), full_matrices=False)
        u_k = u[:, :k]
        s_k = s[:k]
        vt_k = vt[:k, :]
        scores = (u_k * s_k).astype(np.float32)
        components = vt_k.astype(np.float32)
        total_var = float(np.sum(s ** 2)) + 1e-12
        explained = ((s_k ** 2) / total_var).astype(np.float32)
        backend = "numpy.linalg.svd"

    # Orient each component so the sharper/heavier tail points positive.
    for j in range(scores.shape[1]):
        if skewness(scores[:, j]) < 0.0:
            scores[:, j] *= -1.0
            components[j, :] *= -1.0

    meta = {
        "backend": backend,
        "n_components": int(scores.shape[1]),
        "explained_variance_ratio_sum": round(float(np.sum(explained)), 6),
        "explained_variance_ratio": [round(float(v), 6) for v in explained],
    }
    return scores, components, meta


def run_extract(cfg: ScoutConfig) -> dict[str, Any]:
    """Execute Stage 2 (extract), returning manifest dict. Skips if cached unless force=True."""
    stage2_dir = ensure_dir(cfg.stage2_dir)
    manifest_path = stage2_dir / "manifest.json"
    axes_path = stage2_dir / "axes.jsonl"

    if not cfg.force and manifest_path.exists() and axes_path.exists():
        existing = read_json(manifest_path)
        if existing.get("status") == "complete" and existing.get("method") == cfg.method:
            logger.info(
                "Stage 2 (extract) already complete (%d surviving axes, %d non-structural). "
                "Use --force to recompute.",
                existing.get("n_surviving_axes", 0),
                existing.get("n_non_structural_axes", 0),
            )
            return existing

    acts, token_pos, rel_pos, metadata = _load_stage1_data(cfg.stage1_dir)
    n_samples, hidden_dim = acts.shape
    logger.info("Stage 2 loaded %d activations of dim %d.", n_samples, hidden_dim)

    mean_vec = acts.mean(axis=0, dtype=np.float64).astype(np.float32)
    x_centered = acts - mean_vec
    np.save(stage2_dir / "mean_activation.npy", mean_vec)

    dead_dropped = 0
    saturated_dropped = 0
    decomp_info: dict[str, Any] = {}

    if cfg.method == "sae":
        import torch
        from axis_scout.sae import train_sae

        model, latent_scores, train_log = train_sae(
            x_centered=x_centered,
            expansion_factor=cfg.sae_expansion,
            l1_coeff=cfg.sae_l1_coeff,
            topk=cfg.sae_topk,
            tied=cfg.sae_tied,
            epochs=cfg.sae_epochs,
            batch_size=cfg.sae_batch_size,
            lr=cfg.sae_lr,
            device_pref=cfg.device,
            seed=cfg.seed,
        )
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "directions": model.decoder_directions().cpu(),
            },
            stage2_dir / "sae_weights.pt",
        )
        write_json_atomic(stage2_dir / "sae_train_log.json", train_log)
        decomp_info = train_log

        total_extracted = latent_scores.shape[1]
        firing_rates = np.mean(latent_scores > 0.0, axis=0)
        keep_indices: list[int] = []
        for j in range(total_extracted):
            fr = float(firing_rates[j])
            if fr <= cfg.min_firing_rate:
                dead_dropped += 1
            elif fr >= cfg.max_firing_rate:
                saturated_dropped += 1
            else:
                keep_indices.append(j)
        logger.info(
            "SAE latents: total=%d | dead_dropped=%d | saturated_dropped=%d | kept=%d",
            total_extracted,
            dead_dropped,
            saturated_dropped,
            len(keep_indices),
        )
    else:
        latent_scores, components, svd_meta = _decompose_svd(
            x_centered=x_centered,
            n_components=cfg.svd_components,
            seed=cfg.seed,
        )
        np.save(stage2_dir / "svd_components.npy", components)
        write_json_atomic(stage2_dir / "svd_info.json", svd_meta)
        decomp_info = svd_meta
        total_extracted = latent_scores.shape[1]
        keep_indices = list(range(total_extracted))

    axis_records: list[dict[str, Any]] = []
    n_structural = 0
    n_non_structural = 0

    for j in keep_indices:
        col = latent_scores[:, j]
        axis_id = f"{cfg.method}_{j:05d}"
        stats = compute_axis_diagnostics(
            activations=col,
            token_positions=token_pos,
            rel_positions=rel_pos,
            metadata=metadata,
            cfg=cfg,
            method=cfg.method,
        )
        split = build_document_grouped_split(
            axis_scores=col,
            metadata=metadata,
            top_k=20,
            bottom_k=10,
            neutral_pool_size=max(16, cfg.quiz_low_count * 2),
            seed=cfg.seed + j,
        )
        if stats["is_structural_noise"]:
            n_structural += 1
        else:
            n_non_structural += 1

        record = {
            "axis_id": axis_id,
            "method": cfg.method,
            "feature_index": int(j),
            "stats": stats,
            "half_a": split["half_a"],
            "half_b": split["half_b"],
        }
        axis_records.append(record)

    # Sort descending by coherence_score so dry-runs (--max-axes N) inspect strongest axes first.
    axis_records.sort(key=lambda r: (-r["stats"]["coherence_score"], r["axis_id"]))
    write_jsonl_atomic(axes_path, axis_records)

    manifest = {
        "stage": "extract",
        "status": "complete",
        "completed_at": utc_now_iso(),
        "method": cfg.method,
        "n_samples": int(n_samples),
        "hidden_dim": int(hidden_dim),
        "n_total_extracted": int(total_extracted),
        "n_dead_dropped": int(dead_dropped),
        "n_saturated_dropped": int(saturated_dropped),
        "n_surviving_axes": len(axis_records),
        "n_structural_noise": int(n_structural),
        "n_non_structural_axes": int(n_non_structural),
        "decomposition": decomp_info,
    }
    write_json_atomic(stage2_dir / "manifest.json", manifest)
    logger.info(
        "Stage 2 complete: %d surviving (%d non-structural, %d structural noise).",
        len(axis_records),
        n_non_structural,
        n_structural,
    )
    return manifest
