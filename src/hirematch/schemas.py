"""Typed dataclasses defining the contracts between HireMatch AI modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExperienceItem:
    """A single parsed work or internship experience entry."""

    title: str | None
    organization: str | None
    start_year: int | None
    end_year: int | None
    duration_years: float | None
    raw: str


@dataclass(frozen=True)
class EducationItem:
    """A single parsed education entry."""

    degree_level: int  # 0=unspecified, 1=associate/diploma, 2=bachelor, 3=master, 4=phd
    degree_label: str
    field: str | None
    institution: str | None
    year: int | None
    raw: str


@dataclass
class ParsedDocument:
    """Structured representation of a resume or job description."""

    raw_text: str
    cleaned_text: str
    doc_type: str  # "resume" or "job"
    title: str | None = None
    sections: dict[str, str] = field(default_factory=dict)
    skills: list[str] = field(default_factory=list)
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    skill_categories: dict[str, list[str]] = field(default_factory=dict)
    experience_years: float = 0.0
    experience_explicit: bool = False
    experience_items: list[ExperienceItem] = field(default_factory=list)
    education_items: list[EducationItem] = field(default_factory=list)
    highest_degree_level: int = 0
    entities: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ModelPrediction:
    """Output of a matching model for a single (resume, job) pair."""

    model_name: str
    raw_score: float
    match_probability: float  # Calibrated or scaled score in [0, 1]
    feature_values: dict[str, float] = field(default_factory=dict)
    feature_contributions: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SkillGapItem:
    """A single missing skill ranked by learning priority."""

    skill: str
    category: str
    requirement_type: str  # "required" or "preferred"
    priority_score: float  # Higher = learn sooner (typically 0-100)
    priority_level: str  # "High", "Medium", or "Low"
    reason: str
    prerequisites: list[str] = field(default_factory=list)
    missing_prerequisites: list[str] = field(default_factory=list)
    suggested_action: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class GapAnalysisReport:
    """Comparison between a candidate's skills and a job's skill requirements."""

    matched_required: list[str]
    missing_required: list[str]
    matched_preferred: list[str]
    missing_preferred: list[str]
    extra_candidate_skills: list[str]
    required_coverage: float  # 0.0 to 1.0
    preferred_coverage: float  # 0.0 to 1.0
    overall_coverage: float  # 0.0 to 1.0
    learning_priorities: list[SkillGapItem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class FactorBreakdown:
    """One weighted factor contributing to the final 0-100 compatibility score."""

    name: str
    key: str
    weight: float
    raw_score: float  # 0.0 to 1.0
    score_out_of_100: float
    weighted_points: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class CompatibilityResult:
    """Full end-to-end result returned for a (resume, job) evaluation."""

    compatibility_score: float  # 0.0 to 100.0
    band: str
    model_prediction: ModelPrediction
    gap_report: GapAnalysisReport
    factors: list[FactorBreakdown]
    explanation_summary: str
    candidate: ParsedDocument
    job: ParsedDocument

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary suitable for CLI/Web JSON output."""
        return {
            "compatibility_score": round(self.compatibility_score, 2),
            "band": self.band,
            "explanation_summary": self.explanation_summary,
            "factors": [f.to_dict() for f in self.factors],
            "model_prediction": self.model_prediction.to_dict(),
            "gap_analysis": self.gap_report.to_dict(),
            "candidate": self.candidate.to_dict(),
            "job": self.job.to_dict(),
        }
