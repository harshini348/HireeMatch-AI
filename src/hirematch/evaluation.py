"""Ranking and classification metrics for evaluating resume-job matching models.

Uses leakage-free grouped cross-validation (grouped by `job_id`) so models are
always evaluated on *unseen* job descriptions. Pure NumPy/SciPy implementation
keeps evaluation fast, transparent, and portable.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr

from hirematch.config import BINARY_RELEVANCE_THRESHOLD
from hirematch.modeling import BaseMatcher
from hirematch.schemas import ParsedDocument


def dcg_at_k(relevances: Sequence[int | float], k: int) -> float:
    """Compute Discounted Cumulative Gain at cutoff K using exponential gain."""
    total = 0.0
    for rank_idx, rel in enumerate(relevances[:k], start=1):
        total += (2.0 ** float(rel) - 1.0) / math.log2(rank_idx + 1.0)
    return total


def ndcg_at_k(y_true: Sequence[int | float], y_score: Sequence[float], k: int = 5) -> float:
    """Compute Normalized DCG at K for a single query (job) ranking."""
    if not y_true or k <= 0:
        return 0.0
    order = np.argsort(-np.asarray(y_score, dtype=np.float64), kind="mergesort")
    ranked_rel = [y_true[i] for i in order]
    ideal_rel = sorted(y_true, reverse=True)
    idcg = dcg_at_k(ideal_rel, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(ranked_rel, k) / idcg


def precision_at_k(
    y_true: Sequence[int],
    y_score: Sequence[float],
    k: int = 3,
    threshold: int = BINARY_RELEVANCE_THRESHOLD,
) -> float:
    """Fraction of top-K ranked items meeting the binary relevance threshold."""
    if not y_true or k <= 0:
        return 0.0
    order = np.argsort(-np.asarray(y_score, dtype=np.float64), kind="mergesort")[:k]
    hits = sum(1 for i in order if y_true[i] >= threshold)
    return hits / float(len(order))


def recall_at_k(
    y_true: Sequence[int],
    y_score: Sequence[float],
    k: int = 5,
    threshold: int = BINARY_RELEVANCE_THRESHOLD,
) -> float:
    """Fraction of all relevant items retrieved within the top-K."""
    total_relevant = sum(1 for rel in y_true if rel >= threshold)
    if total_relevant == 0 or k <= 0:
        return 0.0
    order = np.argsort(-np.asarray(y_score, dtype=np.float64), kind="mergesort")[:k]
    hits = sum(1 for i in order if y_true[i] >= threshold)
    return hits / float(total_relevant)


def mean_reciprocal_rank(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: int = BINARY_RELEVANCE_THRESHOLD,
) -> float:
    """Reciprocal rank of the first relevant item for a single query (0 if none)."""
    order = np.argsort(-np.asarray(y_score, dtype=np.float64), kind="mergesort")
    for rank, idx in enumerate(order, start=1):
        if y_true[idx] >= threshold:
            return 1.0 / rank
    return 0.0


def safe_spearman(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    """Compute Spearman rank correlation, returning 0.0 for constant inputs."""
    if len(y_true) < 2:
        return 0.0
    corr = spearmanr(y_true, y_score).statistic
    if corr is None or math.isnan(float(corr)):
        return 0.0
    return float(corr)


def roc_auc_binary(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC using the Mann-Whitney U statistic."""
    n_pos = int(np.sum(y_true_bin == 1))
    n_neg = int(np.sum(y_true_bin == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    ranks = rankdata(y_score, method="average")
    pos_rank_sum = float(np.sum(ranks[y_true_bin == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def average_precision_binary(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    """Compute PR-AUC (Average Precision) for binary relevance labels."""
    n_pos = int(np.sum(y_true_bin == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true_bin[order]
    cum_tp = np.cumsum(y_sorted)
    ranks = np.arange(1, y_sorted.size + 1, dtype=np.float64)
    precisions = cum_tp / ranks
    return float(np.sum(precisions * y_sorted) / float(n_pos))


def compute_ranking_summary(
    job_ids: Sequence[str],
    y_true: Sequence[int],
    y_score: Sequence[float],
    k_precision: int = 3,
    k_ndcg: int = 5,
    threshold: int = BINARY_RELEVANCE_THRESHOLD,
) -> dict[str, float]:
    """Aggregate per-job ranking metrics and global binary ROC-AUC / PR-AUC."""
    grouped: dict[str, tuple[list[int], list[float]]] = {}
    for jid, lbl, scr in zip(job_ids, y_true, y_score):
        bucket = grouped.setdefault(jid, ([], []))
        bucket[0].append(int(lbl))
        bucket[1].append(float(scr))

    ndcgs: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    mrrs: list[float] = []
    for labels_j, scores_j in grouped.values():
        if any(lbl > 0 for lbl in labels_j):
            ndcgs.append(ndcg_at_k(labels_j, scores_j, k=k_ndcg))
        if any(lbl >= threshold for lbl in labels_j):
            precs.append(precision_at_k(labels_j, scores_j, k=k_precision, threshold=threshold))
            recs.append(recall_at_k(labels_j, scores_j, k=k_ndcg, threshold=threshold))
            mrrs.append(mean_reciprocal_rank(labels_j, scores_j, threshold=threshold))

    y_bin = np.asarray([1 if int(lbl) >= threshold else 0 for lbl in y_true], dtype=np.int64)
    scores_arr = np.asarray(y_score, dtype=np.float64)

    return {
        f"ndcg@{k_ndcg}": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        f"precision@{k_precision}": round(float(np.mean(precs)) if precs else 0.0, 4),
        f"recall@{k_ndcg}": round(float(np.mean(recs)) if recs else 0.0, 4),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
        "spearman": round(safe_spearman(y_true, y_score), 4),
        "roc_auc": round(roc_auc_binary(y_bin, scores_arr), 4),
        "pr_auc": round(average_precision_binary(y_bin, scores_arr), 4),
    }


def _group_k_fold_indices(groups: Sequence[str], n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic round-robin GroupKFold splitting over sorted unique group IDs."""
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 distinct job_ids for grouped cross-validation.")
    actual_splits = min(n_splits, len(unique_groups))
    group_to_fold = {g: idx % actual_splits for idx, g in enumerate(unique_groups)}
    fold_ids = np.asarray([group_to_fold[g] for g in groups], dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(actual_splits):
        val_idx = np.where(fold_ids == fold)[0]
        train_idx = np.where(fold_ids != fold)[0]
        splits.append((train_idx, val_idx))
    return splits


def evaluate_matcher_group_cv(
    matcher_factory: Callable[[], BaseMatcher],
    pairs: Sequence[tuple[ParsedDocument, ParsedDocument]],
    labels: Sequence[int],
    job_ids: Sequence[str],
    n_splits: int = 4,
    threshold: int = BINARY_RELEVANCE_THRESHOLD,
) -> tuple[dict[str, float], np.ndarray]:
    """Run GroupKFold CV grouped by job_id and return (metrics_dict, oof_scores)."""
    splits = _group_k_fold_indices(job_ids, n_splits=n_splits)
    oof_scores = np.zeros(len(pairs), dtype=np.float64)

    for train_idx, val_idx in splits:
        train_pairs = [pairs[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_pairs = [pairs[i] for i in val_idx]

        # Fit strictly on training jobs to avoid leaking validation job vocabulary or IDF.
        matcher = matcher_factory()
        matcher.fit(train_pairs, train_labels)
        oof_scores[val_idx] = matcher.predict_scores(val_pairs)

    metrics = compute_ranking_summary(job_ids, labels, oof_scores.tolist(), threshold=threshold)
    return metrics, oof_scores
