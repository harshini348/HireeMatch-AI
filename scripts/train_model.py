"""Train and persist the default HireMatch AI matching model."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hirematch.config import DEFAULT_MODEL_PATH, RANDOM_SEED
from hirematch.pipeline import train_default_matcher


def main() -> None:
    matcher = train_default_matcher(save_path=DEFAULT_MODEL_PATH, random_state=RANDOM_SEED)
    print(f"Saved {matcher.name} to {DEFAULT_MODEL_PATH} (seed={RANDOM_SEED})")
    print("Standardized feature weights:")
    for name, weight in sorted(matcher.get_feature_weights().items(), key=lambda kv: -abs(kv[1])):
        print(f"  {name:<26} {weight:+.4f}")


if __name__ == "__main__":
    main()
