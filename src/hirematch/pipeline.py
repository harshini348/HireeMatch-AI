"""End-to-end HireMatch AI orchestration pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from hirematch.config import (
    DEFAULT_JOBS_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PAIRS_PATH,
    DEFAULT_RESUMES_PATH,
    RANDOM_SEED,
    SCORING_WEIGHTS,
)
from hirematch.gap_analysis import analyze_skill_gap
from hirematch.modeling import BaseMatcher, HybridLogisticMatcher, load_matcher, save_matcher
from hirematch.preprocessing import parse_job_description, parse_resume
from hirematch.schemas import CompatibilityResult, ParsedDocument
from hirematch.scoring import compute_compatibility


def load_dataset(
    resumes_path: Path = DEFAULT_RESUMES_PATH,
    jobs_path: Path = DEFAULT_JOBS_PATH,
    pairs_path: Path = DEFAULT_PAIRS_PATH,
) -> tuple[
    dict[str, dict[str, object]],
    dict[str, dict[str, object]],
    list[dict[str, object]],
]:
    """Load the synthetic JSONL/CSV dataset into memory."""
    resumes: dict[str, dict[str, object]] = {}
    with resumes_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                resumes[str(rec["resume_id"])] = rec

    jobs: dict[str, dict[str, object]] = {}
    with jobs_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                jobs[str(rec["job_id"])] = rec

    pair_rows: list[dict[str, object]] = []
    with pairs_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pair_rows.append({
                "resume_id": row["resume_id"],
                "job_id": row["job_id"],
                "relevance_label": int(row["relevance_label"]),
                "latent_score": float(row.get("latent_score", 0.0)),
                "same_track": int(row.get("same_track", 0)),
            })
    return resumes, jobs, pair_rows


def build_parsed_pairs(
    resumes: dict[str, dict[str, object]],
    jobs: dict[str, dict[str, object]],
    pair_rows: Sequence[dict[str, object]],
) -> tuple[
    list[tuple[ParsedDocument, ParsedDocument]],
    list[int],
    list[str],
    list[str],
    dict[str, ParsedDocument],
    dict[str, ParsedDocument],
]:
    """Parse resumes and jobs once and assemble aligned (pair, label, ids) lists."""
    parsed_resumes = {rid: parse_resume(str(rec["text"])) for rid, rec in resumes.items()}
    parsed_jobs = {jid: parse_job_description(str(rec["text"])) for jid, rec in jobs.items()}

    pairs: list[tuple[ParsedDocument, ParsedDocument]] = []
    labels: list[int] = []
    resume_ids: list[str] = []
    job_ids: list[str] = []
    for row in pair_rows:
        rid = str(row["resume_id"])
        jid = str(row["job_id"])
        pairs.append((parsed_resumes[rid], parsed_jobs[jid]))
        labels.append(int(row["relevance_label"]))
        resume_ids.append(rid)
        job_ids.append(jid)
    return pairs, labels, resume_ids, job_ids, parsed_resumes, parsed_jobs


def train_default_matcher(
    save_path: Path | None = DEFAULT_MODEL_PATH,
    random_state: int = RANDOM_SEED,
) -> HybridLogisticMatcher:
    """Train the default HybridLogisticMatcher on data/ and optionally persist it."""
    resumes, jobs, pair_rows = load_dataset()
    pairs, labels, _, _, parsed_resumes, parsed_jobs = build_parsed_pairs(resumes, jobs, pair_rows)
    corpus = list(parsed_resumes.values()) + list(parsed_jobs.values())
    matcher = HybridLogisticMatcher(random_state=random_state)
    matcher.fit(pairs, labels, corpus=corpus)
    if save_path is not None:
        save_matcher(matcher, save_path)
    return matcher


class HireMatchPipeline:
    """High-level interface for scoring, explaining, and ranking resumes vs jobs."""

    def __init__(
        self,
        matcher: BaseMatcher | None = None,
        model_path: Path = DEFAULT_MODEL_PATH,
        weights: dict[str, float] | None = None,
        auto_train: bool = True,
    ) -> None:
        self.weights = dict(weights or SCORING_WEIGHTS)
        if matcher is not None:
            self.matcher = matcher
        elif model_path.exists():
            self.matcher = load_matcher(model_path)
        elif auto_train:
            self.matcher = train_default_matcher(save_path=model_path)
        else:
            raise FileNotFoundError(f"Model artifact not found at {model_path}.")

    def _skill_idf(self) -> dict[str, float] | None:
        extractor = getattr(self.matcher, "extractor", None)
        return getattr(extractor, "skill_idf", None)

    def match(self, resume_text: str, job_text: str) -> CompatibilityResult:
        """Analyze one resume against one job description and return full explanation."""
        candidate = parse_resume(resume_text)
        job = parse_job_description(job_text)
        prediction = self.matcher.predict_pair(candidate, job)
        gap_report = analyze_skill_gap(candidate, job, skill_idf=self._skill_idf())
        return compute_compatibility(
            candidate=candidate,
            job=job,
            model_prediction=prediction,
            gap_report=gap_report,
            weights=self.weights,
        )

    def rank_resumes(self, resume_texts: Sequence[str], job_text: str) -> list[CompatibilityResult]:
        """Score and rank multiple resumes against a single job description."""
        results = [self.match(text, job_text) for text in resume_texts]
        results.sort(key=lambda res: res.compatibility_score, reverse=True)
        return results

    def rank_jobs(self, resume_text: str, job_texts: Sequence[str]) -> list[CompatibilityResult]:
        """Score and rank multiple job descriptions for a single candidate resume."""
        results = [self.match(resume_text, text) for text in job_texts]
        results.sort(key=lambda res: res.compatibility_score, reverse=True)
        return results
