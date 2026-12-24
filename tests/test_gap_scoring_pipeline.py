"""Unit tests for gap analysis, compatibility scoring, pipeline, CLI, and web API."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hirematch.cli import format_report
from hirematch.config import SAMPLES_DIR, SCORING_WEIGHTS
from hirematch.gap_analysis import analyze_skill_gap
from hirematch.pipeline import HireMatchPipeline
from hirematch.preprocessing import parse_job_description, parse_resume
from hirematch.schemas import ModelPrediction
from hirematch.scoring import compute_compatibility


class TestGapAnalysisAndScoring(unittest.TestCase):
    def test_gap_analysis_prioritizes_required_over_preferred_and_tracks_prereqs(self) -> None:
        cand = parse_resume("Skills: Python, Linux, Git, Machine Learning.")
        jd = parse_job_description(
            """ML Platform Role
Required Qualifications
- Python, Machine Learning, Docker, SQL
Preferred Qualifications
- Kubernetes, RAG
"""
        )
        gap = analyze_skill_gap(cand, jd)
        self.assertEqual(gap.matched_required, ["Machine Learning", "Python"])
        self.assertEqual(gap.missing_required, ["Docker", "SQL"])
        self.assertEqual(gap.missing_preferred, ["Kubernetes", "RAG"])
        self.assertAlmostEqual(gap.required_coverage, 0.5, places=4)
        # Required missing skills must outrank preferred missing skills.
        self.assertEqual(gap.learning_priorities[0].requirement_type, "required")
        # Docker prerequisite (Linux) is met, whereas RAG prerequisites are missing.
        rag_item = next(p for p in gap.learning_priorities if p.skill == "RAG")
        self.assertTrue(len(rag_item.missing_prerequisites) > 0)

    def test_compatibility_score_bounds_and_exact_weight_sum(self) -> None:
        cand = parse_resume("Skills: Python, SQL, ML. 3 years of experience. B.S. in Computer Science.")
        jd = parse_job_description("Required: Python, SQL, Machine Learning. 2+ years of experience. Bachelor's degree.")
        gap = analyze_skill_gap(cand, jd)
        pred = ModelPrediction(model_name="dummy", raw_score=2.0, match_probability=0.9)
        result = compute_compatibility(cand, jd, pred, gap, weights=SCORING_WEIGHTS)

        self.assertGreaterEqual(result.compatibility_score, 0.0)
        self.assertLessEqual(result.compatibility_score, 100.0)
        self.assertEqual(result.band, "Strong Match")
        self.assertAlmostEqual(sum(f.weight for f in result.factors), 1.0, places=4)
        self.assertAlmostEqual(
            sum(f.weighted_points for f in result.factors),
            result.compatibility_score,
            delta=0.15,
        )

    def test_empty_job_skills_handled_gracefully(self) -> None:
        cand = parse_resume("Skills: Python.")
        jd = parse_job_description("We are looking for a curious teammate who loves learning.")
        gap = analyze_skill_gap(cand, jd)
        self.assertEqual(gap.required_coverage, 1.0)
        self.assertTrue(len(gap.notes) >= 1)


class TestPipelineAndCli(unittest.TestCase):
    def test_end_to_end_pipeline_and_cli_report(self) -> None:
        pipeline = HireMatchPipeline()
        resume_text = (SAMPLES_DIR / "resume_ml_student.txt").read_text(encoding="utf-8")
        jd_text = (SAMPLES_DIR / "jd_ml_intern.txt").read_text(encoding="utf-8")

        result = pipeline.match(resume_text, jd_text)
        self.assertGreaterEqual(result.compatibility_score, 60.0)
        self.assertIn("Python", result.gap_report.matched_required)
        self.assertIn("Docker", result.gap_report.missing_required)

        report_text = format_report(result)
        self.assertIn("HireMatch AI", report_text)
        self.assertIn("Skill Gap Analysis", report_text)

        as_json = json.dumps(result.to_dict())
        self.assertIn("compatibility_score", as_json)

    def test_pipeline_ranks_relevant_resume_above_unrelated(self) -> None:
        pipeline = HireMatchPipeline()
        ml_resume = (SAMPLES_DIR / "resume_ml_student.txt").read_text(encoding="utf-8")
        frontend_resume = """Frontend Developer
Skills: HTML, CSS, JavaScript, React, Tailwind CSS, Vue.js
Experience
Frontend Developer | Web Studio | 2024 - Present
- Built responsive marketing landing pages.
"""
        jd_text = (SAMPLES_DIR / "jd_ml_intern.txt").read_text(encoding="utf-8")
        ranked = pipeline.rank_resumes([frontend_resume, ml_resume], jd_text)
        self.assertGreater(ranked[0].compatibility_score, ranked[1].compatibility_score)
        self.assertIn("Riya Sharma", ranked[0].candidate.raw_text)


if __name__ == "__main__":
    unittest.main()
