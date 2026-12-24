"""Skill gap analysis and prerequisite-aware learning priority ranking."""

from __future__ import annotations

from hirematch.schemas import GapAnalysisReport, ParsedDocument, SkillGapItem
from hirematch.taxonomy import SKILL_UNLOCKS, get_skill_spec


def _priority_label(score: float) -> str:
    if score >= 70.0:
        return "High"
    if score >= 45.0:
        return "Medium"
    return "Low"


def analyze_skill_gap(
    candidate: ParsedDocument,
    job: ParsedDocument,
    skill_idf: dict[str, float] | None = None,
) -> GapAnalysisReport:
    """Compare candidate skills against job required & preferred skills.

    Learning priorities combine:
    - Requirement tier: required skills outrank preferred skills.
    - Foundational importance: `core_weight` from taxonomy + corpus IDF rarity.
    - Prerequisite readiness: skills whose prerequisites the candidate already holds
      get boosted (quick wins); advanced skills with missing prerequisites note them.
    - Unlock value: foundational skills that unlock other missing skills are prioritized.
    """
    cand_set = set(candidate.skills)
    req_set = set(job.required_skills or job.skills)
    pref_set = set(job.preferred_skills) - req_set
    all_job_set = req_set | pref_set

    matched_req = sorted(cand_set & req_set)
    missing_req = sorted(req_set - cand_set)
    matched_pref = sorted(cand_set & pref_set)
    missing_pref = sorted(pref_set - cand_set)
    extra_skills = sorted(cand_set - all_job_set)

    req_cov = len(matched_req) / len(req_set) if req_set else 1.0
    pref_cov = len(matched_pref) / len(pref_set) if pref_set else 1.0
    overall_cov = (
        len(cand_set & all_job_set) / len(all_job_set)
        if all_job_set
        else 1.0
    )

    missing_all = set(missing_req) | set(missing_pref)
    priorities: list[SkillGapItem] = []

    for skill in sorted(missing_all):
        is_required = skill in req_set
        spec = get_skill_spec(skill)
        category = spec.category if spec else "Other"
        core_weight = spec.core_weight if spec else 1.0
        prereqs = list(spec.prerequisites) if spec else []
        missing_prereqs = [p for p in prereqs if p not in cand_set]
        unlocked_missing = [s for s in SKILL_UNLOCKS.get(skill, []) if s in missing_all]

        # Base tier score (required skills dominate).
        base = 55.0 if is_required else 25.0
        # Core importance multiplier (0.75 - 1.30 -> up to +18 pts).
        importance_pts = (core_weight - 0.7) * 28.0
        # Optional corpus IDF boost (up to +8 pts for rarer discriminating skills).
        idf_pts = 0.0
        if skill_idf and skill in skill_idf:
            idf_pts = min(8.0, max(0.0, (skill_idf[skill] - 1.0) * 3.2))

        # Prerequisite readiness adjustment.
        if not missing_prereqs:
            readiness_pts = 10.0
            readiness_note = "Prerequisites met — strong immediate next step."
        else:
            readiness_pts = -min(12.0, 5.0 * len(missing_prereqs))
            readiness_note = f"Build {', '.join(missing_prereqs)} first for smoother ramp-up."

        # Unlock bonus for foundational skills that open up other missing job skills.
        unlock_pts = min(10.0, 5.0 * len(unlocked_missing))

        raw_priority = max(5.0, min(100.0, base + importance_pts + idf_pts + readiness_pts + unlock_pts))
        tier_text = "Required by job description." if is_required else "Preferred / nice-to-have skill."
        unlock_text = f" Also unlocks {', '.join(unlocked_missing)}." if unlocked_missing else ""
        reason = f"{tier_text} {readiness_note}{unlock_text}"

        action = (
            spec.action_tip
            if spec and spec.action_tip
            else f"Complete a focused mini-project demonstrating {skill} and document results in GitHub."
        )

        priorities.append(
            SkillGapItem(
                skill=skill,
                category=category,
                requirement_type="required" if is_required else "preferred",
                priority_score=round(raw_priority, 1),
                priority_level=_priority_label(raw_priority),
                reason=reason.strip(),
                prerequisites=prereqs,
                missing_prerequisites=missing_prereqs,
                suggested_action=action,
            )
        )

    priorities.sort(key=lambda item: (-item.priority_score, item.requirement_type != "required", item.skill))

    notes: list[str] = []
    if not all_job_set:
        notes.append("No recognized canonical skills were extracted from the job description; check input formatting or expand taxonomy.")
    elif not missing_req:
        notes.append("You meet every recognized required skill for this role.")
    else:
        notes.append(f"Closing {len(missing_req)} required skill gap(s) will yield the biggest lift in compatibility.")
    if not pref_set:
        notes.append("No separate preferred/nice-to-have skill section was detected; preferred coverage defaults to neutral credit.")

    return GapAnalysisReport(
        matched_required=matched_req,
        missing_required=missing_req,
        matched_preferred=matched_pref,
        missing_preferred=missing_pref,
        extra_candidate_skills=extra_skills,
        required_coverage=round(req_cov, 4),
        preferred_coverage=round(pref_cov, 4),
        overall_coverage=round(overall_cov, 4),
        learning_priorities=priorities,
        notes=notes,
    )
