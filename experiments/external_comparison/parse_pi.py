"""Recover full structures and, independently, the formula and cell in the CIF header."""
import gzip
import json
import math
import re
import time
import warnings
from collections import Counter
from pathlib import Path

from pymatgen.core import Composition, Lattice
from _utils._generating.postprocess import postprocess
from _utils.processing import cif_parser, extract_data_formula

from mattune.common.paths import RESULTS, CHECKPOINTS
ROOT = RESULTS / "external_comparison"
from mattune.common.runs import output_directory, prepare_output
OUT = output_directory("external_comparison")
TAGS = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")


def header(text):
    counts = Composition(extract_data_formula(text)).get_el_amt_dict()
    cell = [float(re.search(r"(?m)^_cell_" + tag + r"\s+([^\s]+)", text)[1]) for tag in TAGS]
    if min(cell[:3]) <= 0 or any(not 0 < x < 180 for x in cell[3:]):
        raise ValueError("Nonphysical lattice")
    return counts, Lattice.from_parameters(*cell).volume


def sites(text):
    structure = cif_parser(postprocess(text)).parse_structures(primitive=False, on_error="raise")[0]
    return structure.composition.get_el_amt_dict(), structure.volume


def main():
    prepare_output(OUT)
    paths = sorted((ROOT / "raw").glob("s*.json.gz"))
    assert len(paths) == 30
    listing = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in paths:
            with gzip.open(path, "rt") as f:
                generation = json.load(f)
            assert len(generation["cifs"]) == 64
            group = {"seed": generation["seed"], "target": generation["target"],
                     "generation_seconds": generation["seconds"], "rows": []}
            start = time.monotonic()
            for cif in generation["cifs"]:
                row = {}
                for name, parse in (("sites", sites), ("header", header)):
                    try:
                        counts, volume = parse(cif)
                        if not counts or not math.isfinite(volume) or volume <= 0:
                            raise ValueError("Invalid cell")
                        row[name] = {"counts": counts, "volume": float(volume)}
                    except Exception as e:  # Upstream CIF helpers also raise plain Exception for malformed records.
                        row[name] = {"error": type(e).__name__}
                group["rows"].append(row)
            group["parsing_seconds"] = time.monotonic() - start
            listing.append(group)
            print(path.name, Counter("error" in r["sites"] for r in group["rows"]), flush=True)
    with gzip.open(OUT / "parsed.json.gz.part", "wt") as f:
        json.dump(listing, f, allow_nan=False)
    (OUT / "parsed.json.gz.part").replace(OUT / "parsed.json.gz")


if __name__ == "__main__":
    main()
