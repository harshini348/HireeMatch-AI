"""Interpretable 0-100 job compatibility scoring with factor breakdown."""

from __future__ import annotations

from hirematch.config import SCORE_BANDS, SCORING_WEIGHTS
from hirematch.schemas import (
    CompatibilityResult,
    FactorBreakdown,
    GapAnalysisReport,
    ModelPrediction,
    ParsedDocument,
)

DEGREE_LABELS: dict[int, str] = {
    0: "Unspecified",
    1: "Associate/Diploma",
    2: "Bachelor's",
    3: "Master's",
    4: "PhD",
}


def _score_band(score: float) -> str:
    for threshold, label in SCORE_BANDS:
        if score >= threshold:
            return label
    return "Weak Match"


def _experience_factor(candidate: ParsedDocument, job: ParsedDocument) -> tuple[float, str]:
    if not job.experience_explicit or job.experience_years <= 0:
        return 1.0, (
            f"No minimum years required/detected in job description "
            f"(candidate shows {candidate.experience_years:g} yrs)."
        )
    if candidate.experience_years >= job.experience_years:
        return 1.0, (
            f"Candidate has {candidate.experience_years:g} yrs vs "
            f"{job.experience_years:g}+ yrs requested (meets requirement)."
        )
    ratio = max(0.0, min(1.0, candidate.experience_years / job.experience_years))
    return ratio, (
        f"Candidate has {candidate.experience_years:g} yrs vs "
        f"{job.experience_years:g}+ yrs requested ({ratio * 100:.0f}% of threshold)."
    )


def _education_factor(candidate: ParsedDocument, job: ParsedDocument) -> tuple[float, str]:
    req_lbl = DEGREE_LABELS.get(job.highest_degree_level, "Unspecified")
    cand_lbl = DEGREE_LABELS.get(candidate.highest_degree_level, "Unspecified")
    if job.highest_degree_level <= 0:
        return 1.0, f"No specific degree requirement detected (candidate: {cand_lbl})."
    if candidate.highest_degree_level >= job.highest_degree_level:
        return 1.0, f"Candidate degree ({cand_lbl}) meets or exceeds requested ({req_lbl})."
    if candidate.highest_degree_level == 0:
        return 0.5, f"Degree not detected in resume; job requests {req_lbl} (neutral 50%)."
    ratio = max(0.4, candidate.highest_degree_level / job.highest_degree_level)
    return ratio, f"Candidate degree ({cand_lbl}) is below requested ({req_lbl})."


def compute_compatibility(
    candidate: ParsedDocument,
    job: ParsedDocument,
    model_prediction: ModelPrediction,
    gap_report: GapAnalysisReport,
    weights: dict[str, float] | None = None,
) -> CompatibilityResult:
    """Combine ML match score, skill coverage, experience, and education into 0-100 score."""
    w = dict(weights or SCORING_WEIGHTS)
    weight_sum = sum(w.values())
    if weight_sum <= 0:
        raise ValueError("Scoring weights must sum to a positive number.")
    w = {k: v / weight_sum for k, v in w.items()}

    exp_raw, exp_detail = _experience_factor(candidate, job)
    edu_raw, edu_detail = _education_factor(candidate, job)

    ml_raw = max(0.0, min(1.0, model_prediction.match_probability))
    req_raw = max(0.0, min(1.0, gap_report.required_coverage))
    pref_raw = max(0.0, min(1.0, gap_report.preferred_coverage))

    req_total = len(gap_report.matched_required) + len(gap_report.missing_required)
    pref_total = len(gap_report.matched_preferred) + len(gap_report.missing_preferred)

    factors = [
        FactorBreakdown(
            name="ML Match Score",
            key="ml_match",
            weight=round(w["ml_match"], 4),
            raw_score=round(ml_raw, 4),
            score_out_of_100=round(ml_raw * 100.0, 1),
            weighted_points=round(ml_raw * w["ml_match"] * 100.0, 2),
            detail=(
                f"Predicted fit probability from {model_prediction.model_name} "
                f"using TF-IDF, SVD semantics, BM25, and structured overlap."
            ),
        ),
        FactorBreakdown(
            name="Required Skill Coverage",
            key="required_skills",
            weight=round(w["required_skills"], 4),
            raw_score=round(req_raw, 4),
            score_out_of_100=round(req_raw * 100.0, 1),
            weighted_points=round(req_raw * w["required_skills"] * 100.0, 2),
            detail=(
                f"Matched {len(gap_report.matched_required)} of {req_total} required skill(s)."
                if req_total > 0
                else "No explicit required skills detected; neutral full credit assigned."
            ),
        ),
        FactorBreakdown(
            name="Experience Alignment",
            key="experience",
            weight=round(w["experience"], 4),
            raw_score=round(exp_raw, 4),
            score_out_of_100=round(exp_raw * 100.0, 1),
            weighted_points=round(exp_raw * w["experience"] * 100.0, 2),
            detail=exp_detail,
        ),
        FactorBreakdown(
            name="Education Alignment",
            key="education",
            weight=round(w["education"], 4),
            raw_score=round(edu_raw, 4),
            score_out_of_100=round(edu_raw * 100.0, 1),
            weighted_points=round(edu_raw * w["education"] * 100.0, 2),
            detail=edu_detail,
        ),
        FactorBreakdown(
            name="Preferred Skill Coverage",
            key="preferred_skills",
            weight=round(w["preferred_skills"], 4),
            raw_score=round(pref_raw, 4),
            score_out_of_100=round(pref_raw * 100.0, 1),
            weighted_points=round(pref_raw * w["preferred_skills"] * 100.0, 2),
            detail=(
                f"Matched {len(gap_report.matched_preferred)} of {pref_total} preferred skill(s)."
                if pref_total > 0
                else "No separate preferred skills listed; neutral full credit assigned."
            ),
        ),
    ]

    total_score = round(max(0.0, min(100.0, sum(f.weighted_points for f in factors))), 1)
    band = _score_band(total_score)

    top_strengths = sorted(factors, key=lambda f: f.raw_score, reverse=True)
    best_factor = top_strengths[0]
    weakest_factor = top_strengths[-1]

    summary_parts = [
        f"Overall compatibility is {total_score:.1f}/100 ({band}).",
        f"Strongest factor: {best_factor.name} ({best_factor.score_out_of_100:.0f}%).",
    ]
    if gap_report.missing_required:
        preview = ", ".join(gap_report.missing_required[:4])
        suffix = f" (+{len(gap_report.missing_required) - 4} more)" if len(gap_report.missing_required) > 4 else ""
        summary_parts.append(f"Key missing required skills: {preview}{suffix}.")
    else:
        summary_parts.append("All detected required skills are covered.")

    if weakest_factor.raw_score < 0.75:
        summary_parts.append(f"Biggest improvement lever: {weakest_factor.name} ({weakest_factor.score_out_of_100:.0f}%).")

    return CompatibilityResult(
        compatibility_score=total_score,
        band=band,
        model_prediction=model_prediction,
        gap_report=gap_report,
        factors=factors,
        explanation_summary=" ".join(summary_parts),
        candidate=candidate,
        job=job,
    )
