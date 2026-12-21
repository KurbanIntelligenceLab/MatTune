"""Recompute the 96 held-out training relaxations used for volume calibration."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from mattune.guidance.volume import fingerprint, split
from mattune.provenance import provenance
from mattune.train.conditioned import TRAIN_SHA, training_rows


def starting_structure(row, rank):
    from pymatgen.core import Lattice
    from mattune.structure import place
    cell = Lattice.from_parameters(*row.lengths,*row.angles).matrix.tolist()
    volume = abs(float(np.linalg.det(cell)))
    if not math.isclose(volume,row.volume,rel_tol=1e-4):
        raise ValueError("Invalid training cell")
    seed = rank%3
    geometry = place(row.formula,cell,[839021,seed,rank])
    return dict(seed=seed,index=rank,arm="MP-20 train",cell=cell,volume=volume,
                target=row.density,density=row.density*row.volume/volume,**geometry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new path for the calibration results.")
    from mattune.structure import calculator, relax_slot
    selected,_ = split(training_rows())
    calc = calculator()
    result = dict(provenance(),train_sha256=TRAIN_SHA,records=[])
    for rank, row in enumerate(selected):
        source = starting_structure(row,rank)
        trial = relax_slot(source,calc)
        record = dict(rank=rank,seed=rank%3,split="calibration" if rank<72 else "diagnostic",
                      completed=trial["completed"],converged=trial["converged"],geometry=trial["geometry"],
                      steps=trial.get("steps"),failure=trial.get("failure"))
        if trial["completed"]:
            final = trial["final"]
            record.update(volume=final["volume"],shortest=final["shortest"],force=final["max_generalized_force"])
        result["records"].append(record)
        print(rank,record["converged"],record["geometry"],flush=True)
    result["records_sha256"] = fingerprint(result["records"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result,stream,allow_nan=False)


if __name__ == "__main__":
    main()
