"""Rebuild the two CatBoost rankers on one CPU from the supplied training tables."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/retrained.joblib",
                        help="destination for the newly fitted model (default: artifacts/retrained.joblib)")
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT / "run_limited.py"), sys.executable,
                    str(ROOT / "training_core.py"), str(args.output.resolve())], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
