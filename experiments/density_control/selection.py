"""Generate and rank the four development settings on the fixed selection grid."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from mattune.evaluation.selection import aggregate, select
from mattune.generate import draw, load_model
from mattune.provenance import provenance
from mattune.train.decoder import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs=3, required=True, type=Path)
    parser.add_argument("--guidance", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(Path("configs/density_control.json").read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(protocol["threads"])
    summaries = {}
    meta = dict(provenance(), guidance_sha256=digest(args.guidance))
    for setting in protocol["settings"]:
        records = []
        for seed, path in enumerate(args.checkpoints):
            model = load_model(path, args.guidance, setting=setting)
            if model.seed != seed:
                raise ValueError("Supply checkpoints in seed order 0, 1, 2")
            for target in protocol["targets"]:
                rng = np.random.default_rng([protocol["stream"], seed, *np.asarray(target, dtype="<f8").tobytes()])
                raw = draw(model, target, protocol["attempts"], rng)
                rows = [[r["formula_counts"],r["volume_angstrom3"]] if r["decoded"] else None for r in raw]
                records.append(dict(seed=seed, target=target, checkpoint_sha256=digest(path), rows=rows))
        with gzip.open(args.out / f"{setting}.json.gz", "xt") as handle:
            json.dump(records, handle, allow_nan=False)
        summaries[setting] = aggregate(records, protocol)
    result = dict(meta, protocol=protocol, summaries=summaries, selected=select(summaries))
    (args.out / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Selected", result["selected"])


if __name__ == "__main__":
    main()
