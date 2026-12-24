"""Unit tests for NLP preprocessing, normalization, and entity extraction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hirematch.preprocessing import (
    clean_text,
    extract_skills,
    normalize_skill,
    parse_job_description,
    parse_resume,
    split_into_sections,
)


class TestPreprocessing(unittest.TestCase):
    def test_clean_text_normalizes_bullets_and_whitespace(self) -> None:
        raw = "  Summary\r\n\u2022 Built   ML\tmodels\n\n\n\nExperience  "
        cleaned = clean_text(raw)
        self.assertIn("- Built ML models", cleaned)
        self.assertNotIn("\r", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_skill_alias_normalization(self) -> None:
        self.assertEqual(normalize_skill("JS"), "JavaScript")
        self.assertEqual(normalize_skill("k8s"), "Kubernetes")
        self.assertEqual(normalize_skill("sklearn"), "Scikit-learn")
        self.assertEqual(normalize_skill("Postgres"), "PostgreSQL")
        self.assertEqual(normalize_skill("NLP"), "Natural Language Processing")
        self.assertIsNone(normalize_skill("nonexistent_skill_xyz"))

    def test_extract_skills_handles_aliases_and_avoids_false_positives(self) -> None:
        text = (
            "We want to go to production quickly and read papers. "
            "Must know JS, TS, k8s, C++, C#, sklearn, NLP, Postgres, and ReactJS. "
            "Curriculum Vitae (CV) attached."
        )
        skills = set(extract_skills(text))
        for expected in {
            "JavaScript",
            "TypeScript",
            "Kubernetes",
            "C++",
            "C#",
            "Scikit-learn",
            "Natural Language Processing",
            "PostgreSQL",
            "React",
        }:
            self.assertIn(expected, skills)
        # Ensure common English words/abbreviations do not trigger false skill matches.
        self.assertNotIn("Go", skills)
        self.assertNotIn("R", skills)
        self.assertNotIn("Computer Vision", skills)
        # "JavaScript" should not spuriously extract "Java".
        self.assertNotIn("Java", skills)

    def test_standalone_go_and_r_languages_are_extracted(self) -> None:
        skills = set(extract_skills("Skills: Python, R, Go, SQL"))
        self.assertIn("Python", skills)
        self.assertIn("R", skills)
        self.assertIn("Go", skills)
        self.assertIn("SQL", skills)

    def test_split_into_sections(self) -> None:
        doc = """Jane Doe
Summary
ML student.

Skills
Python, SQL

Education
B.Tech in Computer Science, ABC University (2026)
"""
        sections = split_into_sections(doc)
        self.assertIn("summary", sections)
        self.assertIn("skills", sections)
        self.assertIn("education", sections)

    def test_parse_resume_extracts_experience_education_and_entities(self) -> None:
        resume = """Alex Rivera
Machine Learning Engineer
Email: alex@example.com | GitHub: https://github.com/alexr

Experience
ML Intern | Aperture AI | Jan 2024 - Jan 2025
- Built NLP classifiers using Python and PyTorch.

Research Assistant | State University | Jun 2023 - Jun 2024
- Evaluated ML pipelines.

Education
B.S. in Computer Science, State University (2024)

Certifications
AWS Certified Cloud Practitioner
"""
        parsed = parse_resume(resume)
        self.assertEqual(parsed.doc_type, "resume")
        # Merged interval Jun 2023 - Jan 2025 ~= 1.67 years (no double-counting overlap).
        self.assertGreater(parsed.experience_years, 1.4)
        self.assertLess(parsed.experience_years, 2.0)
        self.assertEqual(parsed.highest_degree_level, 2)
        self.assertIn("alex@example.com", parsed.entities["emails"])
        self.assertIn("Python", parsed.skills)
        self.assertIn("PyTorch", parsed.skills)
        self.assertEqual(len(parsed.entities["certifications"]), 1)

    def test_parse_job_description_separates_required_and_preferred(self) -> None:
        jd = """Junior ML Engineer
Required Qualifications
- 1+ years of experience with Python, ML, and SQL.
- Bachelor's degree in Computer Science.

Preferred Qualifications
- Nice to have: Docker, Kubernetes, and Hugging Face.
"""
        parsed = parse_job_description(jd)
        self.assertTrue(parsed.experience_explicit)
        self.assertEqual(parsed.experience_years, 1.0)
        self.assertEqual(parsed.highest_degree_level, 2)
        self.assertIn("Python", parsed.required_skills)
        self.assertIn("Machine Learning", parsed.required_skills)
        self.assertIn("Docker", parsed.preferred_skills)
        self.assertIn("Kubernetes", parsed.preferred_skills)
        self.assertNotIn("Docker", parsed.required_skills)


if __name__ == "__main__":
    unittest.main()
