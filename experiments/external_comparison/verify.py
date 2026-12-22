"""Replay saved attempts, including correction, and verify the reported outcomes."""
import argparse
import json
from pathlib import Path

from mattune.evaluation.validation import verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(verify(args.results), ensure_ascii=False, indent=2))
