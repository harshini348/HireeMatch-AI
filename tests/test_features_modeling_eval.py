"""Unit tests for feature extraction, ML matchers, and ranking metrics."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hirematch.config import RANDOM_SEED
from hirematch.evaluation import (
    average_precision_binary,
    evaluate_matcher_group_cv,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    roc_auc_binary,
)
from hirematch.features import FEATURE_NAMES, PairFeatureExtractor
from hirematch.modeling import (
    HybridLogisticMatcher,
    HybridRidgeMatcher,
    TfidfCosineMatcher,
    load_matcher,
    save_matcher,
)
from hirematch.pipeline import build_parsed_pairs, load_dataset
from hirematch.preprocessing import parse_job_description, parse_resume


class TestFeaturesAndModeling(unittest.TestCase):
    def test_feature_extractor_is_deterministic_and_bounded(self) -> None:
        r1 = parse_resume("Skills: Python, ML, sklearn, SQL. 2 years of experience. B.S. in Computer Science.")
        r2 = parse_resume("Skills: JS, React, HTML, CSS. 1 year of experience.")
        j1 = parse_job_description("Required: Python, Machine Learning, Scikit-learn, SQL. 2+ years of experience.")
        ext1 = PairFeatureExtractor(svd_components=2, random_state=RANDOM_SEED).fit([r1, r2, j1])
        ext2 = PairFeatureExtractor(svd_components=2, random_state=RANDOM_SEED).fit([r1, r2, j1])

        f1 = ext1.extract_pair_dict(r1, j1)
        f2 = ext2.extract_pair_dict(r1, j1)
        self.assertEqual(set(f1.keys()), set(FEATURE_NAMES))
        self.assertEqual(f1, f2)
        for val in f1.values():
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)
        # Canonical alias normalization: sklearn == Scikit-learn, ML == Machine Learning.
        self.assertEqual(f1["required_skill_coverage"], 1.0)
        self.assertGreater(ext1.extract_pair_dict(r1, j1)["tfidf_cosine"], ext1.extract_pair_dict(r2, j1)["tfidf_cosine"])

    def test_logistic_matcher_beats_tfidf_and_persists(self) -> None:
        resumes, jobs, pair_rows = load_dataset()
        pairs, labels, _, job_ids, _, _ = build_parsed_pairs(resumes, jobs, pair_rows)

        base_metrics, _ = evaluate_matcher_group_cv(
            lambda: TfidfCosineMatcher(random_state=RANDOM_SEED),
            pairs,
            labels,
            job_ids,
            n_splits=4,
        )
        ml_metrics, _ = evaluate_matcher_group_cv(
            lambda: HybridLogisticMatcher(random_state=RANDOM_SEED),
            pairs,
            labels,
            job_ids,
            n_splits=4,
        )
        self.assertGreaterEqual(ml_metrics["ndcg@5"], base_metrics["ndcg@5"])
        self.assertGreaterEqual(ml_metrics["roc_auc"], 0.80)

        model = HybridLogisticMatcher(random_state=RANDOM_SEED).fit(pairs, labels)
        pred_before = model.predict_pair(pairs[0][0], pairs[0][1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matcher.joblib"
            save_matcher(model, path)
            loaded = load_matcher(path)
            pred_after = loaded.predict_pair(pairs[0][0], pairs[0][1])
            self.assertAlmostEqual(pred_before.match_probability, pred_after.match_probability, places=6)

    def test_ridge_matcher_outputs_unit_interval_scores(self) -> None:
        resumes, jobs, pair_rows = load_dataset()
        pairs, labels, _, _, _, _ = build_parsed_pairs(resumes, jobs, pair_rows)
        model = HybridRidgeMatcher(random_state=RANDOM_SEED).fit(pairs, labels)
        scores = model.predict_scores(pairs[:10])
        self.assertTrue(np.all((scores >= 0.0) & (scores <= 1.0)))


class TestEvaluationMetrics(unittest.TestCase):
    def test_exact_ndcg_precision_recall_mrr(self) -> None:
        y_true = [2, 0, 1, 2, 0]
        perfect_scores = [0.9, 0.1, 0.5, 0.8, 0.0]
        self.assertAlmostEqual(ndcg_at_k(y_true, perfect_scores, k=5), 1.0, places=6)
        self.assertAlmostEqual(precision_at_k(y_true, perfect_scores, k=2, threshold=2), 1.0, places=6)
        self.assertAlmostEqual(recall_at_k(y_true, perfect_scores, k=2, threshold=2), 1.0, places=6)
        self.assertAlmostEqual(mean_reciprocal_rank(y_true, [0.1, 0.9, 0.2, 0.5, 0.0], threshold=2), 0.5, places=6)

        # Manual check for a non-ideal ordering: [0, 2, 1]
        dcg = (2**0 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
        idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3) + (2**0 - 1) / math.log2(4)
        self.assertAlmostEqual(ndcg_at_k([0, 2, 1], [0.9, 0.6, 0.2], k=3), dcg / idcg, places=6)

    def test_roc_auc_and_pr_auc(self) -> None:
        y_bin = np.asarray([1, 1, 0, 0])
        scores = np.asarray([0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(roc_auc_binary(y_bin, scores), 1.0, places=6)
        self.assertAlmostEqual(average_precision_binary(y_bin, scores), 1.0, places=6)
        # Tied predictions give AUC = 0.5
        self.assertAlmostEqual(roc_auc_binary(y_bin, np.asarray([0.5, 0.5, 0.5, 0.5])), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
