"""Apply the count search to saved MatTune proposals."""
import argparse
import gzip
import json
import math
from pathlib import Path

from mattune.crystal.correction import correct
from mattune.provenance import provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--single-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("Target must be positive and finite.")
    if args.output.exists():
        parser.error("Choose a new output path.")
    opener = gzip.open if args.input.suffix == ".gz" else open
    with opener(args.input, "rt") as stream:
        pool = json.load(stream)
    rows = pool.get("raw_rows", pool.get("rows"))
    if not rows or any("decoded" not in r for r in rows):
        parser.error("Expected MatTune rows, including failed attempts.")
    updated = [correct(x, args.target, single_only=args.single_only) for x in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(dict(provenance(), target=args.target, raw_rows=rows, rows=updated,
                       correction="single" if args.single_only else "paired"), stream, allow_nan=False)
