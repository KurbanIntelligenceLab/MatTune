"""Sample the ten validation requests from three trained MatTune checkpoints."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from mattune.generate import draw, load_model
from mattune.provenance import provenance
from mattune.train.decoder import digest

CONFIG = Path(__file__).resolve().parents[2] / "configs/external_comparison.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs=3, type=Path, required=True, help="In seed order 0, 1, 2")
    parser.add_argument("--guidance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grid = json.loads(CONFIG.read_text())
    folder = args.output / "mattune"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(grid["mattune_threads"])
    common = dict(provenance(), arm="MatTune", threads=grid["mattune_threads"], stream=grid["stream"],
                  precision="float32", torch=str(torch.__version__), config_sha256=digest(CONFIG),
                  guidance_sha256=digest(args.guidance))
    for seed, checkpoint in zip(grid["seeds"], args.checkpoints, strict=True):
        model = load_model(checkpoint, args.guidance)
        if model.seed != seed:
            raise ValueError(f"Expected training seed {seed} for {checkpoint}")
        checkpoint_hash = digest(checkpoint)
        for target in grid["targets"]:
            path = folder / f"s{seed}-t{target:g}.json.gz"
            meta = dict(common, seed=seed, target=target, checkpoint_sha256=checkpoint_hash)
            if path.exists():
                with gzip.open(path) as f:
                    saved = json.load(f)
                if saved["meta"] != meta or len(saved["rows"]) != 256:
                    raise ValueError(f"Incompatible partial run at {path}")
                continue
            rng = np.random.default_rng([grid["stream"], seed, *np.asarray(target, dtype="<f8").tobytes()])
            rows = draw(model, target, grid["blocks"] * grid["batch"], rng)
            if len(rows) != 256:
                raise ValueError(f"Incomplete MatTune sample at {target}")
            with gzip.open(path, "xt") as f:
                json.dump(dict(meta=meta, rows=rows), f, allow_nan=False)
            print(path, flush=True)


if __name__ == "__main__":
    main()
