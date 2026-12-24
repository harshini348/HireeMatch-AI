"""Feature extraction combining lexical, latent semantic (SVD), and structured signals.

Why TF-IDF + Latent Semantic Analysis (SVD) + canonical skill features?
1. Deterministic, fast, and zero runtime downloads (reproducible offline).
2. Canonical skill normalization resolves synonyms ("JS" == "JavaScript") before
   both lexical and semantic scoring.
3. Exact truncated SVD via `scipy.sparse.linalg.svds` (or `np.linalg.svd` on small
   matrices) avoids brittle compiled Cython extensions and makes the math transparent.
4. Interpretable engineered features allow linear/calibrated rankers to explain
   *why* a resume matched a job description.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from hirematch.config import DEFAULT_SVD_COMPONENTS, RANDOM_SEED
from hirematch.preprocessing import normalize_for_vectorization
from hirematch.schemas import ParsedDocument

FEATURE_NAMES: tuple[str, ...] = (
    "tfidf_cosine",
    "svd_cosine",
    "bm25_norm",
    "required_skill_coverage",
    "preferred_skill_coverage",
    "skill_jaccard",
    "skill_idf_overlap",
    "experience_ratio",
    "education_match",
    "title_token_overlap",
)

_TOKEN_RE = re.compile(r"[a-z0-9+#.]{2,}")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "will", "you", "your", "our", "their", "have", "has", "had", "into", "about",
    "role", "team", "work", "working", "strong", "experience", "years", "year",
}


def _tokenize_simple(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


class PairFeatureExtractor:
    """Fits corpus-level text/skill statistics and extracts pairwise match features."""

    def __init__(
        self,
        svd_components: int = DEFAULT_SVD_COMPONENTS,
        random_state: int = RANDOM_SEED,
        max_features: int = 4000,
    ) -> None:
        self.svd_components = svd_components
        self.random_state = random_state
        self.max_features = max_features

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
            max_features=self.max_features,
            token_pattern=r"(?u)\b[A-Za-z0-9_+#.-]{2,}\b",
        )
        # Right singular projection matrix V_k^T of shape (k, n_vocab) for LSA.
        self.svd_components_: np.ndarray | None = None
        self.skill_idf: dict[str, float] = {}
        self.token_idf: dict[str, float] = {}
        self.avg_doc_len: float = 1.0
        self._is_fitted: bool = False

    def fit(self, documents: Iterable[ParsedDocument]) -> "PairFeatureExtractor":
        """Fit TF-IDF, SVD semantic projection, and IDF statistics on a corpus."""
        docs = list(documents)
        if len(docs) < 2:
            raise ValueError("PairFeatureExtractor.fit requires at least 2 documents.")

        texts = [normalize_for_vectorization(doc.cleaned_text, doc.skills) for doc in docs]
        tfidf_matrix = self.vectorizer.fit_transform(texts)

        # Clamp SVD components to matrix rank bounds for small corpora.
        n_docs, n_vocab = tfidf_matrix.shape
        max_k = min(self.svd_components, n_docs - 1, n_vocab - 1)
        if max_k >= 2:
            rng = np.random.default_rng(self.random_state)
            if n_docs <= 120:
                # Exact deterministic SVD on compact corpora.
                dense = tfidf_matrix.toarray().astype(np.float64)
                _, singular_vals, vt = np.linalg.svd(dense, full_matrices=False)
                components = vt[:max_k]
                # Deterministic sign convention (largest-magnitude entry positive).
                for i in range(components.shape[0]):
                    pivot = int(np.argmax(np.abs(components[i])))
                    if components[i, pivot] < 0:
                        components[i] *= -1.0
                _ = singular_vals
                self.svd_components_ = components
            else:
                v0 = rng.standard_normal(min(n_docs, n_vocab))
                _, singular_vals, vt = svds(tfidf_matrix, k=max_k, v0=v0)
                order = np.argsort(-singular_vals)
                components = vt[order]
                for i in range(components.shape[0]):
                    pivot = int(np.argmax(np.abs(components[i])))
                    if components[i, pivot] < 0:
                        components[i] *= -1.0
                self.svd_components_ = components
        else:
            self.svd_components_ = None

        # Smoothed IDF per canonical skill for importance-weighted overlap and gap analysis.
        skill_df: Counter[str] = Counter()
        token_df: Counter[str] = Counter()
        total_len = 0
        for doc in docs:
            for skill in set(doc.skills):
                skill_df[skill] += 1
            tokens = _tokenize_simple(normalize_for_vectorization(doc.cleaned_text, doc.skills))
            total_len += len(tokens)
            for tok in set(tokens):
                token_df[tok] += 1

        self.skill_idf = {
            skill: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            for skill, df in skill_df.items()
        }
        self.token_idf = {
            tok: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for tok, df in token_df.items()
        }
        self.avg_doc_len = max(1.0, total_len / n_docs)
        self._is_fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("PairFeatureExtractor must be fitted before transforming pairs.")

    def _bm25_normalized(
        self,
        candidate: ParsedDocument,
        job: ParsedDocument,
        k1: float = 1.5,
        b: float = 0.75,
        cand_tokens: list[str] | None = None,
        job_tokens: set[str] | None = None,
    ) -> float:
        """Compute BM25 score of candidate resume against job query, scaled to [0, 1]."""
        doc_tokens = cand_tokens if cand_tokens is not None else _tokenize_simple(
            normalize_for_vectorization(candidate.cleaned_text, candidate.skills)
        )
        query_tokens = job_tokens if job_tokens is not None else set(
            _tokenize_simple(normalize_for_vectorization(job.cleaned_text, job.skills))
        )
        if not doc_tokens or not query_tokens:
            return 0.0

        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        max_possible = 0.0
        for tok in query_tokens:
            idf = self.token_idf.get(tok, 1.0)
            max_possible += idf * (k1 + 1.0)
            freq = tf.get(tok, 0)
            if freq > 0:
                denom = freq + k1 * (1.0 - b + b * dl / self.avg_doc_len)
                score += idf * (freq * (k1 + 1.0)) / denom
        if max_possible <= 0.0:
            return 0.0
        ratio = score / max_possible
        return float(min(1.0, ratio * 2.2))

    def _text_similarities(self, candidate: ParsedDocument, job: ParsedDocument) -> tuple[float, float]:
        pair_texts = [
            normalize_for_vectorization(candidate.cleaned_text, candidate.skills),
            normalize_for_vectorization(job.cleaned_text, job.skills),
        ]
        tfidf = self.vectorizer.transform(pair_texts)
        tfidf_cos = float((tfidf[0] @ tfidf[1].T).toarray()[0, 0])
        tfidf_cos = float(max(0.0, min(1.0, tfidf_cos)))

        if self.svd_components_ is not None:
            projected = tfidf @ self.svd_components_.T
            dense = normalize(np.asarray(projected, dtype=np.float64))
            svd_cos = float(np.dot(dense[0], dense[1]))
            svd_cos = float(max(0.0, min(1.0, svd_cos)))
        else:
            svd_cos = tfidf_cos
        return tfidf_cos, svd_cos

    @staticmethod
    def _title_overlap(candidate: ParsedDocument, job: ParsedDocument) -> float:
        cand_text = " ".join(
            [candidate.title or "", candidate.sections.get("summary", ""), " ".join(candidate.entities.get("role_signals", []))]
        )
        job_text = " ".join([job.title or "", " ".join(job.entities.get("role_signals", []))])
        drop = {"senior", "junior", "intern", "lead", "associate", "entry", "level", "mid"}
        cand_tokens = set(_tokenize_simple(cand_text)) - drop
        job_tokens = set(_tokenize_simple(job_text)) - drop
        if not cand_tokens or not job_tokens:
            return 0.0
        return float(len(cand_tokens & job_tokens) / max(1, len(job_tokens)))

    def _assemble_features(
        self,
        candidate: ParsedDocument,
        job: ParsedDocument,
        tfidf_cos: float,
        svd_cos: float,
        bm25_norm: float,
    ) -> dict[str, float]:
        cand_skills = set(candidate.skills)
        req_skills = set(job.required_skills or job.skills)
        pref_skills = set(job.preferred_skills)
        all_job_skills = set(job.skills)

        req_cov = len(cand_skills & req_skills) / len(req_skills) if req_skills else 1.0
        pref_cov = len(cand_skills & pref_skills) / len(pref_skills) if pref_skills else 1.0
        union = cand_skills | all_job_skills
        jaccard = len(cand_skills & all_job_skills) / len(union) if union else 0.0

        if all_job_skills:
            job_idf_sum = sum(self.skill_idf.get(s, 1.5) for s in all_job_skills)
            hit_idf_sum = sum(self.skill_idf.get(s, 1.5) for s in (cand_skills & all_job_skills))
            skill_idf_overlap = hit_idf_sum / max(1e-9, job_idf_sum)
        else:
            skill_idf_overlap = 0.0

        if not job.experience_explicit or job.experience_years <= 0:
            exp_ratio = 1.0
        else:
            exp_ratio = min(1.0, max(0.0, candidate.experience_years / job.experience_years))

        if job.highest_degree_level <= 0:
            edu_match = 1.0
        elif candidate.highest_degree_level >= job.highest_degree_level:
            edu_match = 1.0
        elif candidate.highest_degree_level == 0:
            edu_match = 0.5
        else:
            edu_match = max(0.4, candidate.highest_degree_level / job.highest_degree_level)

        title_overlap = self._title_overlap(candidate, job)

        return {
            "tfidf_cosine": round(tfidf_cos, 6),
            "svd_cosine": round(svd_cos, 6),
            "bm25_norm": round(bm25_norm, 6),
            "required_skill_coverage": round(float(req_cov), 6),
            "preferred_skill_coverage": round(float(pref_cov), 6),
            "skill_jaccard": round(float(jaccard), 6),
            "skill_idf_overlap": round(float(skill_idf_overlap), 6),
            "experience_ratio": round(float(exp_ratio), 6),
            "education_match": round(float(edu_match), 6),
            "title_token_overlap": round(float(title_overlap), 6),
        }

    def extract_pair_dict(self, candidate: ParsedDocument, job: ParsedDocument) -> dict[str, float]:
        """Extract named interpretable features for a single (resume, job) pair."""
        self._check_fitted()
        tfidf_cos, svd_cos = self._text_similarities(candidate, job)
        bm25_norm = self._bm25_normalized(candidate, job)
        return self._assemble_features(candidate, job, tfidf_cos, svd_cos, bm25_norm)

    def transform_pairs(self, pairs: Iterable[tuple[ParsedDocument, ParsedDocument]]) -> np.ndarray:
        """Transform multiple pairs using per-document memoization for speed."""
        self._check_fitted()
        pair_list = list(pairs)
        if not pair_list:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)

        # Deduplicate documents so TF-IDF/SVD/tokenization runs once per unique doc.
        unique_docs: dict[str, int] = {}
        doc_objs: list[ParsedDocument] = []
        for cand, job in pair_list:
            for doc in (cand, job):
                key = doc.cleaned_text
                if key not in unique_docs:
                    unique_docs[key] = len(doc_objs)
                    doc_objs.append(doc)

        norm_texts = [normalize_for_vectorization(d.cleaned_text, d.skills) for d in doc_objs]
        tfidf_mat = self.vectorizer.transform(norm_texts)
        if self.svd_components_ is not None:
            svd_dense = normalize(np.asarray(tfidf_mat @ self.svd_components_.T, dtype=np.float64))
        else:
            svd_dense = None
        token_lists = [_tokenize_simple(t) for t in norm_texts]
        token_sets = [set(tl) for tl in token_lists]

        rows: list[list[float]] = []
        for cand, job in pair_list:
            ci = unique_docs[cand.cleaned_text]
            ji = unique_docs[job.cleaned_text]
            tfidf_cos = float(max(0.0, min(1.0, (tfidf_mat[ci] @ tfidf_mat[ji].T).toarray()[0, 0])))
            svd_cos = (
                float(max(0.0, min(1.0, np.dot(svd_dense[ci], svd_dense[ji]))))
                if svd_dense is not None
                else tfidf_cos
            )
            bm25_norm = self._bm25_normalized(
                cand,
                job,
                cand_tokens=token_lists[ci],
                job_tokens=token_sets[ji],
            )
            feats = self._assemble_features(cand, job, tfidf_cos, svd_cos, bm25_norm)
            rows.append([feats[name] for name in FEATURE_NAMES])
        return np.asarray(rows, dtype=np.float64)
