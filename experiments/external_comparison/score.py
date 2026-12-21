"""Score the two validation archives without loading either generator."""
import argparse
import json
from pathlib import Path

from mattune.evaluation.validation import compare
from mattune.provenance import provenance
from mattune.train.decoder import digest

CONFIG = Path(__file__).resolve().parents[2] / "configs/external_comparison.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("results/external_comparison"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    cfg = json.loads(CONFIG.read_text())
    paths = [args.inputs / name / f"s{s}-t{t:g}.json.gz"
             for name in ("mattune", "pi") for s in cfg["seeds"] for t in cfg["targets"]]
    hashes = {str(p.relative_to(args.inputs)): digest(p) for p in paths}
    report, workload = compare(args.inputs, cfg)
    record = dict(provenance(), protocol=cfg, input_sha256=hashes, workload=workload, **report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(dict(primary=report["primary"], checks=report["checks"], workload=workload), indent=2))


if __name__ == "__main__":
    main()
