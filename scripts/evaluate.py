"""Benchmark unsupervised baselines and supervised ML matchers via GroupKFold CV.

Groups folds by `job_id` so every validation prediction is made on an *unseen*
job description — avoiding vocabulary/IDF/target leakage across train and test.

Outputs:
- reports/metrics.json
- reports/evaluation_overview.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hirematch.config import RANDOM_SEED, REPORTS_DIR
from hirematch.evaluation import evaluate_matcher_group_cv
from hirematch.modeling import (
    Bm25Matcher,
    HybridGradientBoostingMatcher,
    HybridLogisticMatcher,
    HybridRidgeMatcher,
    TfidfCosineMatcher,
)
from hirematch.pipeline import build_parsed_pairs, load_dataset


def _plot_overview(
    summary_table: dict[str, dict[str, float]],
    feature_weights: dict[str, float],
    output_path: Path,
) -> None:
    """Create a clean 2-panel portfolio chart comparing models and feature weights."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Ranking & discrimination metrics across models
    ax = axes[0]
    models = list(summary_table.keys())
    display_labels = {
        "TF-IDF Cosine": "TF-IDF\nCosine",
        "BM25 Baseline": "BM25\nBaseline",
        "Hybrid Logistic": "Hybrid\nLogistic*",
        "Hybrid Ridge": "Hybrid\nRidge",
        "Hybrid GBDT": "Hybrid\nGBDT",
    }
    x_labels = [display_labels.get(m, m) for m in models]
    metrics_to_plot = [
        ("ndcg@5", "NDCG@5", "#2563eb"),
        ("precision@3", "Precision@3", "#0f766e"),
        ("mrr", "MRR", "#7c3aed"),
        ("roc_auc", "ROC-AUC", "#ea580c"),
    ]
    x = np.arange(len(models))
    width = 0.19
    for idx, (m_key, m_label, color) in enumerate(metrics_to_plot):
        vals = [summary_table[m][m_key] for m in models]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width=width, label=m_label, color=color, alpha=0.9)
        for bar, val in zip(bars, vals):
            if m_key == "ndcg@5":
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1e293b", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Score (higher is better)", fontsize=9.5, color="#334155")
    ax.set_title("GroupKFold CV on Unseen Jobs (4 folds)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    # Right panel: Standardized Logistic Regression weights
    ax2 = axes[1]
    pretty_feature_names = {
        "tfidf_cosine": "TF-IDF Cosine",
        "svd_cosine": "SVD Cosine (LSA)",
        "bm25_norm": "BM25 Norm",
        "required_skill_coverage": "Required Skill Coverage",
        "preferred_skill_coverage": "Preferred Skill Coverage",
        "skill_jaccard": "Skill Jaccard",
        "skill_idf_overlap": "Skill IDF Overlap",
        "experience_ratio": "Experience Ratio",
        "education_match": "Education Match",
        "title_token_overlap": "Title Token Overlap",
    }
    sorted_items = sorted(feature_weights.items(), key=lambda kv: kv[1])
    names = [pretty_feature_names.get(k, k.replace("_", " ").title()) for k, _ in sorted_items]
    weights = [v for _, v in sorted_items]
    colors = ["#0f766e" if v >= 0 else "#dc2626" for v in weights]
    y_pos = np.arange(len(names))
    ax2.barh(y_pos, weights, color=colors, height=0.62, alpha=0.9)
    ax2.axvline(0, color="#475569", linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8.8)
    ax2.set_xlabel("Standardized Coefficient (log-odds)", fontsize=9.5, color="#334155")
    ax2.set_title("Hybrid Logistic Regression Feature Weights", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("HireMatch AI — Evaluation Summary (*default production model)", fontsize=12.5, fontweight="bold", color="#0f172a", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    resumes, jobs, pair_rows = load_dataset()
    pairs, labels, _, job_ids, parsed_resumes, parsed_jobs = build_parsed_pairs(resumes, jobs, pair_rows)

    evaluators = {
        "TF-IDF Cosine": lambda: TfidfCosineMatcher(random_state=RANDOM_SEED),
        "BM25 Baseline": lambda: Bm25Matcher(random_state=RANDOM_SEED),
        "Hybrid Logistic": lambda: HybridLogisticMatcher(random_state=RANDOM_SEED),
        "Hybrid Ridge": lambda: HybridRidgeMatcher(random_state=RANDOM_SEED),
        "Hybrid GBDT": lambda: HybridGradientBoostingMatcher(random_state=RANDOM_SEED),
    }

    summary: dict[str, dict[str, float]] = {}
    for label, factory in evaluators.items():
        metrics, _ = evaluate_matcher_group_cv(
            matcher_factory=factory,
            pairs=pairs,
            labels=labels,
            job_ids=job_ids,
            n_splits=4,
        )
        summary[label] = metrics

    # Fit full default logistic model for transparent feature-weight inspection.
    full_corpus = list(parsed_resumes.values()) + list(parsed_jobs.values())
    default_model = HybridLogisticMatcher(random_state=RANDOM_SEED).fit(pairs, labels, corpus=full_corpus)
    weights = default_model.get_feature_weights()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "random_seed": RANDOM_SEED,
        "dataset": {
            "num_resumes": len(resumes),
            "num_jobs": len(jobs),
            "num_pairs": len(pairs),
            "label_counts": {
                "0_weak": sum(1 for y in labels if y == 0),
                "1_partial": sum(1 for y in labels if y == 1),
                "2_strong": sum(1 for y in labels if y == 2),
            },
        },
        "validation_strategy": "GroupKFold (n_splits=4, grouped by job_id; strict unseen-job evaluation)",
        "models": summary,
        "hybrid_logistic_weights": weights,
    }
    metrics_path = REPORTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    plot_path = REPORTS_DIR / "evaluation_overview.png"
    _plot_overview(summary, weights, plot_path)

    print(f"Evaluation complete (seed={RANDOM_SEED}, GroupKFold by job_id, 4 folds):")
    header = f"{'Model':<18} {'NDCG@5':>7} {'P@3':>7} {'R@5':>7} {'MRR':>7} {'Spearman':>9} {'ROC-AUC':>8} {'PR-AUC':>8}"
    print(header)
    print("-" * len(header))
    for name, m in summary.items():
        print(
            f"{name:<18} {m['ndcg@5']:>7.4f} {m['precision@3']:>7.4f} {m['recall@5']:>7.4f} "
            f"{m['mrr']:>7.4f} {m['spearman']:>9.4f} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f}"
        )
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved plot    -> {plot_path}")


if __name__ == "__main__":
    main()
