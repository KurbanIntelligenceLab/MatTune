"""Relax the frozen structural panel or re-evaluate its terminal forces."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

from ase import Atoms
from ase.filters import FrechetCellFilter
import numpy as np

from mattune.structure import calculator, relax_slot
from mattune.structure.transfer import training
from mattune.structure.verify import slots, starts, summarize


def force(query, end, calc):
    atoms = Atoms(query["symbols"], scaled_positions=query["frac"], cell=query["cell"], pbc=True)
    cell_filter = FrechetCellFilter(atoms)
    atoms.set_cell(end["cell"])
    atoms.set_scaled_positions(end["frac"])
    atoms.calc = calc
    return float(np.linalg.norm(cell_filter.get_forces(), axis=1).max())


def run(results, training_csv, output, forces):
    if output.exists():
        raise FileExistsError("Choose an unused output path")
    bank = training(training_csv)
    entries = slots(results)
    calc = calculator()
    source = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    header = dict(commit=source.stdout.strip() or None,
                  runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  inputs_sha256=sha256((results/"structural_relaxation/slots.json.gz").read_bytes()).hexdigest(),
                  packages={k: version(k) for k in ("numpy", "torch", "scipy", "ase", "chgnet", "pymatgen")})
    groups = defaultdict(list)
    records = []
    for x in entries:
        arrangements = starts(x, bank)
        identity = {k:x[k] for k in ("generator", "target", "seed", "block")}
        for mode, query in arrangements.items():
            if forces:
                saved = x[mode]["max_generalized_force"]
                value = force(query, x[mode], calc)
                if not np.isfinite(value):
                    raise ValueError("Nonfinite terminal force")
                row = dict(saved=saved, computed=value, agreement=(saved < .05) == (value < .05))
            else:
                row = relax_slot(query, calc)
                groups[f"{x['generator']} {mode}"].append(row)
                if mode == "maximin" and "transfer" not in arrangements:
                    groups[f"{x['generator']} transfer"].append(row)
            records.append(dict(**identity, placement=mode, result=row))
    if forces:
        summary = dict(endpoints=len(records),
                       changed_convergence=sum(not r["result"]["agreement"] for r in records),
                       max_difference=max(abs(r["result"]["computed"]-r["result"]["saved"]) for r in records))
    else:
        summary = summarize(groups)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as file:
        json.dump(dict(**header, summary=summary, records=records), file, allow_nan=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--training-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forces", action="store_true", help="Check final forces without a BFGS trajectory")
    args = parser.parse_args()
    run(args.results, args.training_csv, args.output, args.forces)
