"""Matching and ranking models for HireMatch AI.

Implements clean, transparent, mathematically exact estimators using NumPy & SciPy:
- TfidfCosineMatcher: unsupervised lexical similarity baseline.
- Bm25Matcher: unsupervised IR-style lexical ranking baseline.
- HybridLogisticMatcher: default supervised model — L2-regularized Logistic Regression
  solved via L-BFGS-B with exact analytical gradients and balanced class weights.
  Chosen for interpretability, calibrated probabilities, and exact log-odds attributions.
- HybridRidgeMatcher: closed-form Ridge Regression trained on graded labels (0, 1, 2 -> 0..1).
- HybridGradientBoostingMatcher: compact pure-NumPy boosted decision-stump ensemble
  used as a non-linear comparator during benchmarking.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from hirematch.config import BINARY_RELEVANCE_THRESHOLD, RANDOM_SEED
from hirematch.features import FEATURE_NAMES, PairFeatureExtractor
from hirematch.schemas import ModelPrediction, ParsedDocument


class BaseMatcher(ABC):
    """Abstract interface shared by all unsupervised baselines and ML matchers."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        pairs: Sequence[tuple[ParsedDocument, ParsedDocument]],
        labels: Sequence[int] | None = None,
        corpus: Sequence[ParsedDocument] | None = None,
    ) -> "BaseMatcher":
        """Fit vectorizer/extractor and (for supervised models) ranking weights."""

    @abstractmethod
    def predict_pair(self, candidate: ParsedDocument, job: ParsedDocument) -> ModelPrediction:
        """Return a structured prediction for a single (resume, job) pair."""

    def predict_scores(self, pairs: Iterable[tuple[ParsedDocument, ParsedDocument]]) -> np.ndarray:
        """Return continuous ranking scores in [0, 1] for a sequence of pairs."""
        return np.asarray([self.predict_pair(c, j).match_probability for c, j in pairs], dtype=np.float64)

    def rank_resumes(
        self,
        resumes: Sequence[ParsedDocument],
        job: ParsedDocument,
    ) -> list[tuple[int, ModelPrediction]]:
        """Rank candidate resumes from highest to lowest fit for a given job."""
        scored = [(idx, self.predict_pair(res, job)) for idx, res in enumerate(resumes)]
        scored.sort(key=lambda item: item[1].match_probability, reverse=True)
        return scored

    def rank_jobs(
        self,
        candidate: ParsedDocument,
        jobs: Sequence[ParsedDocument],
    ) -> list[tuple[int, ModelPrediction]]:
        """Rank job descriptions from highest to lowest fit for a given resume."""
        scored = [(idx, self.predict_pair(candidate, job)) for idx, job in enumerate(jobs)]
        scored.sort(key=lambda item: item[1].match_probability, reverse=True)
        return scored


def _collect_unique_corpus(
    pairs: Sequence[tuple[ParsedDocument, ParsedDocument]],
    corpus: Sequence[ParsedDocument] | None,
) -> list[ParsedDocument]:
    if corpus is not None:
        return list(corpus)
    seen: set[str] = set()
    docs: list[ParsedDocument] = []
    for cand, job in pairs:
        for doc in (cand, job):
            key = doc.cleaned_text
            if key not in seen:
                seen.add(key)
                docs.append(doc)
    return docs


class TfidfCosineMatcher(BaseMatcher):
    """Unsupervised TF-IDF cosine similarity baseline."""

    name = "tfidf_cosine_baseline"

    def __init__(self, random_state: int = RANDOM_SEED) -> None:
        self.extractor = PairFeatureExtractor(random_state=random_state)

    def fit(
        self,
        pairs: Sequence[tuple[ParsedDocument, ParsedDocument]],
        labels: Sequence[int] | None = None,
        corpus: Sequence[ParsedDocument] | None = None,
    ) -> "TfidfCosineMatcher":
        self.extractor.fit(_collect_unique_corpus(pairs, corpus))
        return self

    def predict_pair(self, candidate: ParsedDocument, job: ParsedDocument) -> ModelPrediction:
        feats = self.extractor.extract_pair_dict(candidate, job)
        score = float(max(0.0, min(1.0, feats["tfidf_cosine"])))
        return ModelPrediction(
            model_name=self.name,
            raw_score=round(score, 6),
            match_probability=round(score, 6),
            feature_values=feats,
            feature_contributions={"tfidf_cosine": round(score, 6)},
        )

    def predict_scores(self, pairs: Iterable[tuple[ParsedDocument, ParsedDocument]]) -> np.ndarray:
        X = self.extractor.transform_pairs(pairs)
        idx = FEATURE_NAMES.index("tfidf_cosine")
        return np.clip(X[:, idx], 0.0, 1.0)


class Bm25Matcher(BaseMatcher):
    """Unsupervised BM25 lexical retrieval baseline."""

    name = "bm25_baseline"

    def __init__(self, random_state: int = RANDOM_SEED) -> None:
        self.extractor = PairFeatureExtractor(random_state=random_state)

    def fit(
        self,
        pairs: Sequence[tuple[ParsedDocument, ParsedDocument]],
        labels: Sequence[int] | None = None,
        corpus: Sequence[ParsedDocument] | None = None,
    ) -> "Bm25Matcher":
        self.extractor.fit(_collect_unique_corpus(pairs, corpus))
        return self

    def predict_pair(self, candidate: ParsedDocument, job: ParsedDocument) -> ModelPrediction:
        feats = self.extractor.extract_pair_dict(candidate, job)
        score = float(max(0.0, min(1.0, feats["bm25_norm"])))
        return ModelPrediction(
            model_name=self.name,
            raw_score=round(score, 6),
            match_probability=round(score, 6),
            feature_values=feats,
            feature_contributions={"bm25_norm": round(score, 6)},
        )

    def predict_scores(self, pairs: Iterable[tuple[ParsedDocument, ParsedDocument]]) -> np.ndarray:
        X = self.extractor.transform_pairs(pairs)
        idx = FEATURE_NAMES.index("bm25_norm")
        return np.clip(X[:, idx], 0.0, 1.0)


class HybridLogisticMatcher(BaseMatcher):
    """L2-regularized Logistic Regression solved via L-BFGS-B with balanced weights.

    Objective:
        L(w, b) = sum_i s_i * [log(1 + exp(z_i)) - y_i * z_i] + (1 / (2C)) * ||w||^2
    where z_i = x_i^T w + b and s_i are inverse-frequency balanced class weights.
    """

    name = "hybrid_logistic_regression"

    def __init__(
        self,
        random_state: int = RANDOM_SEED,
        c_value: float = 1.0,
        binary_threshold: int = BINARY_RELEVANCE_THRESHOLD,
    ) -> None:
        self.random_state = random_state
        self.c_value = float(c_value)
        self.binary_threshold = binary_threshold
        self.extractor = PairFeatureExtractor(random_state=random_state)
        self.scaler = StandardScaler()
        self.coef_: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.intercept_: float = 0.0

    def fit(
        self,
        pairs: Sequence[tuple[ParsedDocument, ParsedDocument]],
        labels: Sequence[int] | None = None,
        corpus: Sequence[ParsedDocument] | None = None,
    ) -> "HybridLogisticMatcher":
        if labels is None:
            raise ValueError("HybridLogisticMatcher.fit requires graded or binary labels.")
        self.extractor.fit(_collect_unique_corpus(pairs, corpus))
        X = self.extractor.transform_pairs(pairs)
        Z = self.scaler.fit_transform(X)
        y = np.asarray([1.0 if int(lbl) >= self.binary_threshold else 0.0 for lbl in labels], dtype=np.float64)

        n_samples, n_features = Z.shape
        n_pos = float(np.sum(y == 1.0))
        n_neg = float(n_samples - n_pos)
        if n_pos == 0.0 or n_neg == 0.0:
            raise ValueError("Training split must contain both positive and negative examples.")

        # Balanced sample weights matching sklearn's class_weight="balanced".
        w_pos = n_samples / (2.0 * n_pos)
        w_neg = n_samples / (2.0 * n_neg)
        sample_w = np.where(y == 1.0, w_pos, w_neg)
        reg_strength = 1.0 / max(1e-6, self.c_value)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:n_features]
            b = params[n_features]
            logits = Z @ w + b
            # Numerically stable binary cross-entropy: log(1 + exp(z)) - y*z
            bce = np.logaddexp(0.0, logits) - y * logits
            loss = float(np.sum(sample_w * bce) + 0.5 * reg_strength * np.dot(w, w))

            probs = expit(logits)
            diff = sample_w * (probs - y)
            grad_w = Z.T @ diff + reg_strength * w
            grad_b = float(np.sum(diff))
            return loss, np.concatenate([grad_w, [grad_b]])

        init = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
        self.coef_ = res.x[:n_features].astype(np.float64)
        self.intercept_ = float(res.x[n_features])
        return self

    def get_feature_weights(self) -> dict[str, float]:
        """Return standardized logistic regression coefficients keyed by feature name."""
        return {name: round(float(coef), 4) for name, coef in zip(FEATURE_NAMES, self.coef_)}

    def predict_pair(self, candidate: ParsedDocument, job: ParsedDocument) -> ModelPrediction:
        feats = self.extractor.extract_pair_dict(candidate, job)
        x = np.asarray([[feats[name] for name in FEATURE_NAMES]], dtype=np.float64)
        z = self.scaler.transform(x)[0]
        logit = float(np.dot(z, self.coef_) + self.intercept_)
        prob = float(expit(logit))

        contributions = {
            name: round(float(z[i] * self.coef_[i]), 4)
            for i, name in enumerate(FEATURE_NAMES)
        }
        return ModelPrediction(
            model_name=self.name,
            raw_score=round(logit, 6),
            match_probability=round(max(0.0, min(1.0, prob)), 6),
            feature_values=feats,
            feature_contributions=contributions,
        )

    def predict_scores(self, pairs: Iterable[tuple[ParsedDocument, ParsedDocument]]) -> np.ndarray:
        X = self.extractor.transform_pairs(pairs)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        Z = self.scaler.transform(X)
        return np.clip(expit(Z @ self.coef_ + self.intercept_), 0.0, 1.0)


class HybridRidgeMatcher(BaseMatcher):
    """Closed-form Ridge Regression trained directly on graded relevance labels (0, 1, 2 -> 0..1)."""

    name = "hybrid_ridge_regressor"

    def __init__(self, random_state: int = RANDOM_SEED, alpha: float = 1.0) -> None:
        self.random_state = random_state
        self.alpha = float(alpha)
        self.extractor = PairFeatureExtractor(random_state=random_state)
        self.scaler = StandardScaler()
        self.coef_: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.intercept_: float = 0.0

    def fit(
        self,
        pairs: Sequence[tuple[ParsedDocument, ParsedDocument]],
        labels: Sequence[int] | None = None,
        corpus: Sequence[ParsedDocument] | None = None,
    ) -> "HybridRidgeMatcher":
        if labels is None:
            raise ValueError("HybridRidgeMatcher.fit requires graded labels.")
        self.extractor.fit(_collect_unique_corpus(pairs, corpus))
        X = self.extractor.transform_pairs(pairs)
        Z = self.scaler.fit_transform(X)
        y_raw = np.asarray(labels, dtype=np.float64)
        y = y_raw / max(1.0, float(np.max(y_raw)))

        self.intercept_ = float(np.mean(y))
        y_centered = y - self.intercept_
        n_features = Z.shape[1]
        a_mat = Z.T @ Z + self.alpha * np.eye(n_features, dtype=np.float64)
        b_vec = Z.T @ y_centered
        self.coef_ = np.linalg.solve(a_mat, b_vec)
        return self

    def predict_pair(self, candidate: ParsedDocument, job: ParsedDocument) -> ModelPrediction:
        feats = self.extractor.extract_pair_dict(candidate, job)
        x = np.asarray([[feats[name] for name in FEATURE_NAMES]], dtype=np.float64)
        z = self.scaler.transform(x)[0]
        raw = float(np.dot(z, self.coef_) + self.intercept_)
        prob = max(0.0, min(1.0, raw))
        contributions = {
            name: round(float(z[i] * self.coef_[i]), 4)
            for i, name in enumerate(FEATURE_NAMES)
        }
        return ModelPrediction(
            model_name=self.name,
            raw_score=round(raw, 6),
            match_probability=round(prob, 6),
            feature_values=feats,
            feature_contributions=contributions,
        )

    def predict_scores(self, pairs: Iterable[tuple[ParsedDocument, ParsedDocument]]) -> np.ndarray:
        X = self.extractor.transform_pairs(pairs)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        Z = self.scaler.transform(X)
        return np.clip(Z @ self.coef_ + self.intercept_, 0.0, 1.0)


class HybridGradientBoostingMatcher(BaseMatcher):
    """Lightweight gradient-boosted decision-stump classifier (non-linear comparator)."""

    name = "hybrid_gradient_boosting"

    def __init__(
        self,
        random_state: int = RANDOM_SEED,
        n_estimators: int = 60,
        learning_rate: float = 0.08,
        binary_threshold: int = BINARY_RELEVANCE_THRESHOLD,
    ) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.binary_threshold = binary_threshold
        self.extractor = PairFeatureExtractor(random_state=random_state)
        self.base_logit_: float = 0.0
        # List of (feature_idx, threshold, left_val, right_val)
        self.stumps_: list[tuple[int, float, float, float]] = []
        self.feature_importances_: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    @staticmethod
    def _fit_best_stump(X: np.ndarray, residuals: np.ndarray) -> tuple[int, float, float, float, float]:
        best_sse = float("inf")
        best = (0, 0.0, 0.0, 0.0)
        n_features = X.shape[1]
        for j in range(n_features):
            col = X[:, j]
            vals = np.unique(col)
            if vals.size <= 1:
                continue
            thresholds = 0.5 * (vals[:-1] + vals[1:])
            if thresholds.size > 24:
                idx = np.linspace(0, thresholds.size - 1, 24, dtype=int)
                thresholds = thresholds[idx]
            for thr in thresholds:
                left = col <= thr
                right = ~left
                if not np.any(left) or not np.any(right):
                    continue
                l_mean = float(np.mean(residuals[left]))
                r_mean = float(np.mean(residuals[right]))
                sse = float(
                    np.sum((residuals[left] - l_mean) ** 2)
                    + np.sum((residuals[right] - r_mean) ** 2)
                )
                if sse < best_sse:
                    best_sse = sse
                    best = (j, float(thr), l_mean, r_mean)
        total_sse = float(np.sum((residuals - np.mean(residuals)) ** 2))
        gain = max(0.0, total_sse - best_sse)
        return best[0], best[1], best[2], best[3], gain

    def fit(
        self,
        pairs: Sequence[tuple[ParsedDocument, ParsedDocument]],
        labels: Sequence[int] | None = None,
        corpus: Sequence[ParsedDocument] | None = None,
    ) -> "HybridGradientBoostingMatcher":
        if labels is None:
            raise ValueError("HybridGradientBoostingMatcher.fit requires labels.")
        self.extractor.fit(_collect_unique_corpus(pairs, corpus))
        X = self.extractor.transform_pairs(pairs)
        y = np.asarray([1.0 if int(lbl) >= self.binary_threshold else 0.0 for lbl in labels], dtype=np.float64)

        p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        self.base_logit_ = float(np.log(p0 / (1.0 - p0)))
        logits = np.full(X.shape[0], self.base_logit_, dtype=np.float64)
        self.stumps_ = []
        gains = np.zeros(X.shape[1], dtype=np.float64)

        for _ in range(self.n_estimators):
            probs = expit(logits)
            residuals = y - probs
            feat_idx, thr, l_val, r_val, gain = self._fit_best_stump(X, residuals)
            # Newton-style scaling for logistic loss (bounded for stability on small datasets).
            denom = max(0.15, float(np.mean(probs * (1.0 - probs))))
            l_step = float(np.clip(l_val / denom, -2.0, 2.0))
            r_step = float(np.clip(r_val / denom, -2.0, 2.0))
            self.stumps_.append((feat_idx, thr, l_step, r_step))
            gains[feat_idx] += gain
            update = np.where(X[:, feat_idx] <= thr, l_step, r_step)
            logits += self.learning_rate * update

        total_gain = float(np.sum(gains))
        self.feature_importances_ = gains / total_gain if total_gain > 0 else gains
        return self

    def predict_pair(self, candidate: ParsedDocument, job: ParsedDocument) -> ModelPrediction:
        feats = self.extractor.extract_pair_dict(candidate, job)
        x = np.asarray([feats[name] for name in FEATURE_NAMES], dtype=np.float64)
        logit = self.base_logit_
        for feat_idx, thr, l_step, r_step in self.stumps_:
            logit += self.learning_rate * (l_step if x[feat_idx] <= thr else r_step)
        prob = float(expit(logit))
        importances = {
            name: round(float(imp), 4)
            for name, imp in zip(FEATURE_NAMES, self.feature_importances_)
        }
        return ModelPrediction(
            model_name=self.name,
            raw_score=round(logit, 6),
            match_probability=round(max(0.0, min(1.0, prob)), 6),
            feature_values=feats,
            feature_contributions=importances,
        )

    def predict_scores(self, pairs: Iterable[tuple[ParsedDocument, ParsedDocument]]) -> np.ndarray:
        X = self.extractor.transform_pairs(pairs)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        logits = np.full(X.shape[0], self.base_logit_, dtype=np.float64)
        for feat_idx, thr, l_step, r_step in self.stumps_:
            logits += self.learning_rate * np.where(X[:, feat_idx] <= thr, l_step, r_step)
        return np.clip(expit(logits), 0.0, 1.0)


def save_matcher(matcher: BaseMatcher, path: Path) -> Path:
    """Persist a fitted matcher artifact to disk via joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(matcher, path)
    return path


def load_matcher(path: Path) -> BaseMatcher:
    """Load a previously saved matcher artifact from disk."""
    obj = joblib.load(path)
    if not isinstance(obj, BaseMatcher):
        raise TypeError(f"Expected a BaseMatcher artifact at {path}, got {type(obj).__name__}.")
    return obj
