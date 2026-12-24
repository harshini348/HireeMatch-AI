"""Public API exports for the HireMatch AI package."""

from hirematch.config import RANDOM_SEED, SCORING_WEIGHTS
from hirematch.gap_analysis import analyze_skill_gap
from hirematch.pipeline import HireMatchPipeline
from hirematch.preprocessing import parse_job_description, parse_resume
from hirematch.scoring import compute_compatibility

__all__ = [
    "HireMatchPipeline",
    "RANDOM_SEED",
    "SCORING_WEIGHTS",
    "analyze_skill_gap",
    "compute_compatibility",
    "parse_job_description",
    "parse_resume",
]
__version__ = "1.0.0"
