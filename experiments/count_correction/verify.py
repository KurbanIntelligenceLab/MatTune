"""Replay both search stages on the same proposals and check workload counts."""
import argparse
import json
from pathlib import Path

from mattune.evaluation.validation import verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    verify(args.results)
    saved = json.loads((args.results / "count_correction/workload.json").read_text())
    print(json.dumps(saved["counts"], ensure_ascii=False, indent=2))
