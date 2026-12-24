"""Global configuration, reproducibility constants, and default paths."""

from __future__ import annotations

from pathlib import Path

# Pinned seed shared across dataset generation, SVD, CV splits, and model training.
RANDOM_SEED: int = 42

# Repository paths resolved relative to this package file so scripts work from any cwd.
PACKAGE_DIR: Path = Path(__file__).resolve().parent
SRC_DIR: Path = PACKAGE_DIR.parent
PROJECT_ROOT: Path = SRC_DIR.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLES_DIR: Path = DATA_DIR / "samples"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
STATIC_DIR: Path = PACKAGE_DIR / "static"

DEFAULT_MODEL_PATH: Path = MODELS_DIR / "hirematch_model.joblib"
DEFAULT_RESUMES_PATH: Path = DATA_DIR / "resumes.jsonl"
DEFAULT_JOBS_PATH: Path = DATA_DIR / "jobs.jsonl"
DEFAULT_PAIRS_PATH: Path = DATA_DIR / "pairs.csv"

# Default interpretability-first compatibility weights (must sum to 1.0).
SCORING_WEIGHTS: dict[str, float] = {
    "ml_match": 0.45,
    "required_skills": 0.30,
    "experience": 0.12,
    "education": 0.08,
    "preferred_skills": 0.05,
}

# Relevance threshold converting graded labels (0=poor, 1=partial, 2=strong) to binary.
BINARY_RELEVANCE_THRESHOLD: int = 2

# Default number of Latent Semantic Analysis (SVD) components for dense semantics.
DEFAULT_SVD_COMPONENTS: int = 32

# Score bands for recruiter-friendly compatibility interpretation.
SCORE_BANDS: tuple[tuple[float, str], ...] = (
    (80.0, "Strong Match"),
    (65.0, "Good Match"),
    (45.0, "Moderate Match"),
    (0.0, "Weak Match"),
)
