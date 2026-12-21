"""Check the evidence inventory and reconstruct the reported outcomes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from mattune.evaluation import selection, validation
from mattune.structure import verify as structure


def inventory(results):
    return {str(p.relative_to(results)): sha256(p.read_bytes()).hexdigest()
            for p in sorted(results.rglob("*")) if p.is_file() and p.name.endswith((".json", ".json.gz"))
            and p != results / "manifest.json"}


def check_inventory(results):
    expected = json.loads((results / "manifest.json").read_text())["sha256"]
    actual = inventory(results)
    changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if not actual or changed:
        raise ValueError(f"Missing, changed or unexpected evidence: {changed}")
    index = json.loads((results / "index.json").read_text())
    for name, entry in index.items():
        if entry["summary"] not in actual:
            raise ValueError(f"Missing summary for {name}")
        if (results.parent / "configs").is_dir():
            path = results.parent / entry["configuration"]
            if not path.is_file():
                raise ValueError(f"Missing configuration for {name}")
            if name in ("density_control", "external_comparison"):
                protocol = json.loads((results / entry["summary"]).read_text())["protocol"]
                if json.loads(path.read_text()) != protocol:
                    raise ValueError(f"Protocol mismatch for {name}")
    return len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled.")
    root = args.results.resolve()
    count = check_inventory(root)
    screened = selection.verify(root)
    comparison = validation.verify(root)
    structure_results = structure.verify(root)
    print(json.dumps(dict(verified_records=count, development=screened, validation=comparison,
                          retained={k:v["retained"] for k,v in structure_results.items()}),
                     indent=2, ensure_ascii=False))
