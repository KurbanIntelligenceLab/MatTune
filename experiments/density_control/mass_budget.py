"""Compute the titanium tetrachloride example from the saved validation proposal."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from mattune.crystal.channels import MASS_UNIT
from mattune.generate import load_model


def example(checkpoint, guidance):
    pool = load_model(checkpoint, guidance).pool
    with gzip.open("results/external_comparison/mattune/s0-t2.25.json.gz") as f:
        data = json.load(f)
    row = data["rows"][1]
    volume = row["volume_angstrom3"]
    target = data["meta"]["target"] * volume / MASS_UNIT
    elements = np.asarray(row["tokens"][10:14:2])
    counts = pool.count[row["tokens"][11:14:2]].astype(int)
    scores = pool.score(elements[:1], counts[:1], None, target, volume)
    choices = {}
    for i in np.argsort(-scores[:-1])[:3]:
        token = pool.ids[0][i]
        by_count = pool.score(elements[:1], counts[:1], token, target, volume)
        np.testing.assert_allclose(scores[i], max(by_count))
        choices[pool.v.tokens[token][3:]] = [int(np.argmax(by_count))+1, float(scores[i])]
    return dict(volume_angstrom3=volume, target_mass_u=target, choices=choices, stop=float(scores[-1]),
                remaining_mass_u=(target-np.cumsum(pool.mass[elements]*counts)).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--guidance", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(example(args.checkpoint, args.guidance), indent=2))
