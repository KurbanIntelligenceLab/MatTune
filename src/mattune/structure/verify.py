"""Reconstruct the development panel and score every archived endpoint."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ase import Atoms
import numpy as np

from mattune.crystal.correction import assess, common_balance
from mattune.structure import minimum_distance, place
from mattune.structure.transfer import choose, training

GENERATORS = ("MatTune", "CrystaLLM-π")
TARGETS = (3, 5, 8)
SEEDS = (0, 1, 2)


def slots(results):
    with gzip.open(Path(results) / "structural_relaxation/slots.json.gz") as stream:
        entries = json.load(stream)
    keys = [(x["generator"], x["seed"], x["target"], x["block"]) for x in entries]
    if sorted(keys) != sorted(product(GENERATORS, SEEDS, TARGETS, range(4))):
        raise ValueError("Expected one slot per generator, replicate, request and block")
    return entries


def select(batch, target):
    if len(batch) != 64:
        raise ValueError("Expected 64 attempts")
    for index, proposal in enumerate(batch):
        if proposal is None:
            continue
        row = assess(proposal["counts"], proposal["volume"], target)
        if row["passed"] and common_balance(row["key"]):
            return index, row
    raise ValueError("Missing strict in-band proposal")


def placement_hash(frac):
    coords = np.rint((np.asarray(frac) % 1) * 1e8).astype("<i8") % 10**8
    return sha256(coords.tobytes()).hexdigest()


def starts(x, bank=None):
    index, row = select(x["attempts"], x["target"])
    if index != x["index"]:
        raise ValueError("First qualifying proposal changed")
    query = dict(arm=x["generator"], seed=x["seed"], target=x["target"], index=index,
                 cell=x["cell"], volume=row["volume"], density=row["density"], counts=row["counts"])
    np.testing.assert_allclose(abs(np.linalg.det(query["cell"])), query["volume"], rtol=1e-8)
    key = [839021, x["seed"], x["target"]]
    if x["block"]:
        key.append(x["block"])
    initial = place(row["counts"], query["cell"], key)
    if placement_hash(initial["frac"]) != x["maximin_start_sha256"]:
        raise ValueError("Maximin coordinates changed")
    arrangements = {"maximin": dict(query, **initial)}
    if x["generator"] == "CrystaLLM-π":
        arrangements["native"] = dict(query, **x["native_sites"])
    choice = x["decision"]
    pred = choice["prediction"]
    accepted = pred is not None and .9*x["target"] <= pred <= 1.1*x["target"]
    if choice["accept"] != accepted or accepted != ("transfer" in x):
        raise ValueError("Transfer decision disagrees with predicted density")
    if bank is not None:
        decision, transferred = choose(query, bank)
        if decision["donor"] != choice["donor"] or decision["accept"] != accepted:
            raise ValueError("Transfer donor or acceptance changed")
        if pred is not None:
            np.testing.assert_allclose(decision["prediction"], pred, rtol=1e-10)
        if accepted:
            if placement_hash(transferred["frac"]) != x["transfer_start_sha256"]:
                raise ValueError("Transfer coordinates changed")
            arrangements["transfer"] = dict(query, **transferred)
    for start in arrangements.values():
        if Counter(start["symbols"]) != row["counts"]:
            raise ValueError("Placement changed composition")
    return arrangements


def score(query, end):
    atoms = Atoms(query["symbols"], scaled_positions=end["frac"], cell=end["cell"], pbc=True)
    volume = float(atoms.get_volume())
    density = query["density"] * query["volume"] / volume
    shortest = minimum_distance(atoms)
    force = end["max_generalized_force"]
    if not np.isfinite([force, volume, density, shortest]).all() or force < 0:
        raise ValueError("Invalid endpoint")
    np.testing.assert_allclose([volume, density, shortest],
                               [end["volume"], end["density"], end["shortest"]], rtol=1e-8)
    passed = .9*query["target"] <= density <= 1.1*query["target"]
    return dict(seed=query["seed"], target=query["target"], converged=force < .05,
                in_band=passed, retained=force < .05 and shortest >= .5 and passed,
                geometry=shortest >= .5)


def summarize(groups):
    summary = {}
    for name, rows in groups.items():
        kept = [r for r in rows if r["retained"]]
        summary[name] = dict(slots=len(rows), geometry=sum(int(r["geometry"]) for r in rows),
                             converged=sum(int(r["converged"]) for r in rows),
                             in_band=sum(int(r["in_band"]) for r in rows), retained=len(kept),
                             by_target=[sum(r["target"] == t for r in kept) for t in TARGETS],
                             by_seed=[sum(r["seed"] == s for r in kept) for s in SEEDS])
    return summary


def verify(results=Path("results"), training_csv=None):
    bank = training(Path(training_csv)) if training_csv else None
    groups = defaultdict(list)
    for x in slots(results):
        arrangements = starts(x, bank)
        for mode in ("maximin", "transfer", "native"):
            if mode == "native" and mode not in arrangements:
                continue
            query = arrangements.get(mode, arrangements["maximin"])
            end = x.get(mode, x["maximin"])
            if not 0 <= end["steps"] <= 200:
                raise ValueError("Unexpected number of BFGS steps")
            groups[f"{x['generator']} {mode}"].append(score(query, end))
    summary = summarize(groups)
    expected = json.loads((Path(results)/"structural_relaxation/summary.json").read_text())
    if summary != expected:
        raise ValueError(f"Structural results changed: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--training-csv", type=Path, help="Also regenerate donor choices and transferred sites")
    args = parser.parse_args()
    print(json.dumps(verify(args.results, args.training_csv), indent=2, ensure_ascii=False))
