"""Validate the MP-20 splits, preprocessing, vocabulary and packing window."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mattune.crystal.correction import WINDOW
from mattune.crystal.mp20 import DATA, ELEMENTS, CrystalVocab
from mattune.train.conditioned import prepare, training_rows


def main():
    record = json.loads(Path("results/density_control/materials_inputs.json").read_text())
    ids, cifs = set(), set()
    for split, item in record["splits"].items():
        path = DATA / item["file"]
        if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Unexpected {split} CSV")
        data = pd.read_csv(path, usecols=["material_id", "cif"])
        if len(data) != item["rows"]:
            raise ValueError(f"Unexpected {split} size")
        for seen, column in [(ids,"material_id"),(cifs,"cif")]:
            if data[column].duplicated().any() or seen.intersection(data[column]):
                raise ValueError(f"Repeated {column} in {split}")
            seen.update(data[column])
    rows = training_rows()
    bounds = np.percentile([r.volume / r.n_atoms for r in rows], [1,99])
    np.testing.assert_allclose(bounds, record["packing_window"], rtol=1e-12)
    np.testing.assert_allclose(bounds, [WINDOW["lo_1pct"], WINDOW["hi_99pct"]], rtol=1e-12)
    vocab = CrystalVocab(ELEMENTS)
    tokens = prepare(vocab, rows, 128)[0]
    clipped = sum(max(r.formula.values()) > vocab.N_CNT for r in rows)
    if (tokens.shape, len(vocab), clipped) != ((26910,26),884,39):
        raise ValueError("Unexpected token array or number of clipped formulas")
    print(f"Verified all three MP-20 splits, {len(rows)} training rows and {clipped} clipped formulas")


if __name__ == "__main__":
    main()
