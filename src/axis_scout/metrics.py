"""Structural-noise scoring, coherence/sparsity stats, and verification metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np

from axis_scout.config import ScoutConfig


def _is_whitespace_token(tok: str) -> bool:
    return tok == "" or tok.isspace() or (tok.strip() == "")


def _is_punct_token(tok: str) -> bool:
    stripped = tok.strip()
    if not stripped:
        return False
    return not any(ch.isalnum() for ch in stripped)


def _normalize_token(tok: str) -> str:
    stripped = tok.strip().lower()
    if not stripped:
        return repr(tok)
    return stripped


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Numerically stable Pearson correlation returning 0.0 for constant arrays."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if x64.size < 2:
        return 0.0
    xc = x64 - x64.mean()
    yc = y64 - y64.mean()
    denom = float(np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)))
    if denom < 1e-12:
        return 0.0
    r = float(np.dot(xc, yc) / denom)
    return float(np.clip(r, -1.0, 1.0))


def excess_kurtosis(values: np.ndarray) -> float:
    """Compute Fisher excess kurtosis (normal distribution = 0.0)."""
    x = np.asarray(values, dtype=np.float64)
    if x.size < 4:
        return 0.0
    mean = x.mean()
    diff = x - mean
    var = float(np.mean(diff * diff))
    if var < 1e-18:
        return 0.0
    m4 = float(np.mean((diff * diff) ** 2))
    return float(m4 / (var * var) - 3.0)


def skewness(values: np.ndarray) -> float:
    """Compute sample skewness for orienting signed SVD directions."""
    x = np.asarray(values, dtype=np.float64)
    if x.size < 3:
        return 0.0
    diff = x - x.mean()
    var = float(np.mean(diff * diff))
    if var < 1e-18:
        return 0.0
    m3 = float(np.mean(diff ** 3))
    return float(m3 / (var ** 1.5))


def compute_axis_diagnostics(
    activations: np.ndarray,
    token_positions: np.ndarray,
    rel_positions: np.ndarray,
    metadata: Sequence[dict[str, Any]],
    cfg: ScoutConfig,
    method: str = "sae",
) -> dict[str, Any]:
    """Compute structural-noise filter decision and coherence/sparsity stats for an axis."""
    acts = np.asarray(activations, dtype=np.float64)
    n = acts.size
    if n == 0:
        raise ValueError("Cannot compute diagnostics on empty activation vector.")

    order_desc = np.argsort(-acts, kind="mergesort")
    k20 = min(20, n)
    k30 = min(30, n)
    top20_idx = order_desc[:k20]
    top30_idx = order_desc[:k30]

    # --- Structural-noise checks on top-20 tokens + global positional correlation ---
    top20_tokens = [str(metadata[int(i)].get("token_str", "")) for i in top20_idx]
    ws_count = sum(1 for t in top20_tokens if _is_whitespace_token(t))
    punct_count = sum(1 for t in top20_tokens if _is_punct_token(t))
    non_alnum_count = sum(1 for t in top20_tokens if _is_whitespace_token(t) or _is_punct_token(t))

    norm_tokens_20 = [_normalize_token(t) for t in top20_tokens]
    tok_counts_20 = Counter(norm_tokens_20)
    top_tok, top_tok_count = tok_counts_20.most_common(1)[0]
    unique_tokens_20 = len(tok_counts_20)

    ws_frac = ws_count / k20
    punct_frac = punct_count / k20
    non_alnum_frac = non_alnum_count / k20
    max_tok_frac = top_tok_count / k20
    pos_corr = pearson_corr(acts, token_positions)
    abs_pos_corr = abs(pos_corr)

    reasons: list[str] = []
    if abs_pos_corr > cfg.pos_corr_threshold:
        reasons.append(f"position_corr:{pos_corr:+.3f}")
    if ws_frac >= cfg.whitespace_dom_threshold:
        reasons.append(f"whitespace_dom:{ws_frac:.2f}")
    if punct_frac >= cfg.punct_dom_threshold:
        reasons.append(f"punctuation_dom:{punct_frac:.2f}")
    if non_alnum_frac >= cfg.non_alnum_dom_threshold:
        reasons.append(f"non_alnum_dom:{non_alnum_frac:.2f}")
    if max_tok_frac >= cfg.token_identity_threshold:
        reasons.append(f"token_identity:{top_tok}:{max_tok_frac:.2f}")
    if k20 >= 8 and unique_tokens_20 < cfg.min_unique_tokens_top20:
        reasons.append(f"low_token_variety:{unique_tokens_20}/{k20}")

    structural_noise_score = float(
        min(
            1.0,
            max(abs_pos_corr, ws_frac, punct_frac, non_alnum_frac * 0.95, max_tok_frac),
        )
    )
    is_structural_noise = len(reasons) > 0

    # --- Coherence & sparsity statistics ---
    mean_val = float(acts.mean())
    std_val = float(acts.std())
    positive_mask = acts > 0.0
    positive_rate = float(np.mean(positive_mask))
    if method == "sae":
        firing_rate = positive_rate
    else:
        firing_rate = float(np.mean(acts > (mean_val + 2.0 * std_val))) if std_val > 1e-12 else 0.0

    kurt = excess_kurtosis(acts)
    top20_mean = float(acts[top20_idx].mean())
    median_abs = float(np.median(np.abs(acts)))
    nonzero_median = float(np.median(acts[positive_mask])) if np.any(positive_mask) else 0.0

    if median_abs > 1e-6:
        top_vs_median_ratio = float(top20_mean / median_abs)
        median_was_zero = False
    else:
        denom = max(nonzero_median, std_val, 1e-6)
        top_vs_median_ratio = float(top20_mean / denom)
        median_was_zero = True

    top_vs_std_ratio = float(abs(top20_mean - mean_val) / max(std_val, 1e-6))

    # Cross-position & cross-document diversity in top-30
    top30_tokens = [_normalize_token(str(metadata[int(i)].get("token_str", ""))) for i in top30_idx]
    top30_docs = [str(metadata[int(i)].get("doc_id", f"row_{int(i)}")) for i in top30_idx]
    unique_tokens_30 = len(set(top30_tokens))
    unique_docs_30 = len(set(top30_docs))
    unique_token_ratio_30 = unique_tokens_30 / k30
    unique_doc_ratio_30 = unique_docs_30 / k30
    rel_pos_std_30 = float(np.std(np.asarray(rel_positions, dtype=np.float64)[top30_idx]))

    cross_position_diversity = float(
        0.50 * unique_doc_ratio_30
        + 0.35 * unique_token_ratio_30
        + 0.15 * min(1.0, rel_pos_std_30 / 0.25)
    )

    coherence_score = float(
        (np.log1p(max(0.0, kurt)) + np.log1p(max(0.0, top_vs_std_ratio)))
        * (0.35 + 0.65 * cross_position_diversity)
    )

    return {
        "is_structural_noise": is_structural_noise,
        "structural_noise_score": round(structural_noise_score, 4),
        "structural_noise_reasons": reasons,
        "pos_corr": round(pos_corr, 4),
        "whitespace_frac_top20": round(ws_frac, 4),
        "punct_frac_top20": round(punct_frac, 4),
        "non_alnum_frac_top20": round(non_alnum_frac, 4),
        "max_token_frac_top20": round(max_tok_frac, 4),
        "dominant_token_top20": top_tok,
        "unique_tokens_top20": unique_tokens_20,
        "firing_rate": round(firing_rate, 6),
        "positive_rate": round(positive_rate, 6),
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "kurtosis": round(kurt, 4),
        "top20_mean": round(top20_mean, 6),
        "median_abs": round(median_abs, 6),
        "nonzero_median": round(nonzero_median, 6),
        "median_was_zero": median_was_zero,
        "top_vs_median_ratio": round(top_vs_median_ratio, 4),
        "top_vs_std_ratio": round(top_vs_std_ratio, 4),
        "unique_tokens_top30": unique_tokens_30,
        "unique_token_ratio_top30": round(unique_token_ratio_30, 4),
        "unique_docs_top30": unique_docs_30,
        "unique_doc_ratio_top30": round(unique_doc_ratio_30, 4),
        "rel_pos_std_top30": round(rel_pos_std_30, 4),
        "cross_position_diversity": round(cross_position_diversity, 4),
        "coherence_score": round(coherence_score, 4),
    }


def compute_verification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int | None],
) -> dict[str, Any]:
    """Compute accuracy, balanced accuracy, F1, precision, recall, and Cohen's kappa.

    Any item where ``y_pred`` is None (missing/unparseable answer from the LLM) is
    scored as incorrect (flipped label) so missing items cannot inflate accuracy.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical length.")
    n = len(y_true)
    if n == 0:
        return {
            "n_items": 0,
            "n_answered": 0,
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "cohens_kappa": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }

    tp = fp = tn = fn = 0
    n_answered = 0
    for yt, yp in zip(y_true, y_pred):
        yt_i = 1 if yt else 0
        if yp is None:
            yp_i = 1 - yt_i  # conservative penalty for missing answer
        else:
            n_answered += 1
            yp_i = 1 if yp else 0
        if yt_i == 1 and yp_i == 1:
            tp += 1
        elif yt_i == 0 and yp_i == 1:
            fp += 1
        elif yt_i == 0 and yp_i == 0:
            tn += 1
        else:
            fn += 1

    accuracy = (tp + tn) / n
    pos_total = tp + fn
    neg_total = tn + fp
    tpr = tp / pos_total if pos_total > 0 else 0.0
    tnr = tn / neg_total if neg_total > 0 else 0.0
    if pos_total > 0 and neg_total > 0:
        balanced_accuracy = 0.5 * (tpr + tnr)
    else:
        balanced_accuracy = accuracy

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Cohen's kappa: (p_o - p_e) / (1 - p_e)
    p_o = accuracy
    p_true_pos = pos_total / n
    p_true_neg = neg_total / n
    p_pred_pos = (tp + fp) / n
    p_pred_neg = (tn + fn) / n
    p_e = p_true_pos * p_pred_pos + p_true_neg * p_pred_neg
    kappa = (p_o - p_e) / (1.0 - p_e) if abs(1.0 - p_e) > 1e-12 else 0.0

    return {
        "n_items": n,
        "n_answered": n_answered,
        "accuracy": round(float(accuracy), 4),
        "balanced_accuracy": round(float(balanced_accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "cohens_kappa": round(float(kappa), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
