"""Apply the original chemistry and packing screens on the GPU worker's experiment environment."""
import gzip
import hashlib
import json
import math
import time
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import mean

import torch
from mattune.crystal.mp20 import ATOMIC_MASS
from mattune.crystal.plausibility_screen import _smact_screens
from pymatgen.core import Element

from mattune.common.paths import RESULTS, CHECKPOINTS
ROOT = RESULTS / "external_comparison"
from mattune.common.runs import output_directory, prepare_output
OUT = output_directory("external_comparison")
PAIRS = ROOT.parent / "count_correction"
from mattune.common.config import experiment_config
CONFIG = experiment_config("external_comparison")
TARGETS = tuple(CONFIG["targets"])
SEEDS = tuple(CONFIG["sampling_seeds"])
SCREENS = ("charge_balanced", "electronegativity_ordered", "packing_pass")


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


@lru_cache(None)
def chemistry(key):
    return _smact_screens(dict(key))


def screen(item, window):
    if "error" in item:
        return {"decoded": False}
    amounts = item["counts"]
    fractions = {el: Fraction(str(n)).limit_denominator(10000) for el, n in amounts.items()}
    factor = math.lcm(*(n.denominator for n in fractions.values()))
    formula = {el: int(n * factor) for el, n in fractions.items()}
    if not formula or min(formula.values()) <= 0:
        return {"decoded": False}
    gcd = math.gcd(*formula.values())
    key = tuple(sorted((el, n // gcd) for el, n in formula.items()))
    mass = sum((ATOMIC_MASS[el] if el in ATOMIC_MASS else float(Element(el).atomic_mass)) * n for el, n in amounts.items())
    rho = 1.66053906660 * mass / item["volume"]
    if not 0 < rho < 100:
        return {"decoded": False}
    balanced, ordered = chemistry(key)
    vpa = item["volume"] / sum(amounts.values())
    return dict(decoded=True, density_g_cm3=rho, reduced_formula="".join(e + (str(n) if n > 1 else "") for e,n in key),
                charge_balanced=bool(balanced), electronegativity_ordered=bool(ordered),
                packing_pass=window["lo_1pct"] <= vpa <= window["hi_99pct"])


def metrics(rows, target):
    assert len(rows) == 64
    decoded = [r for r in rows if r["decoded"]]
    in_band = [r for r in decoded if .9 * target <= r["density_g_cm3"] <= 1.1 * target]
    hits = [r for r in in_band if all(r[k] for k in SCREENS)]
    n = len({r["reduced_formula"] for r in hits})
    return dict(decoded=len(decoded), in_band=len(in_band), passed=len(hits), distinct=n, filled=int(n >= 5))


def run():
    prepare_output(OUT)
    window = json.loads((PAIRS / "plausibility_reference.json").read_text())["payload"]["packing_window_angstrom3_per_atom"]
    result = []
    parsed = read(ROOT / "parsed.json.gz")
    assert len(parsed)==30 and {(g["seed"],g["target"]) for g in parsed} == {(s,t) for s in SEEDS for t in TARGETS}
    for group in parsed:
        t = group["target"]
        seed = SEEDS.index(group["seed"])
        path = PAIRS / f"replicate-s{seed}-t{t:g}-off.json.gz"
        changes = read(path.with_name(path.name.replace(".json.gz", "-changes.json.gz")))
        assert changes["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        saved = read(path)
        assert saved["meta"]["seed"] == seed and saved["meta"]["target"] == t and saved["meta"]["stream"] == 929181
        raw = saved["rows"][:64]
        pair = list(raw)
        for stage in ("single", "pair"):
            for i,r in changes["deltas"][stage]:
                if i < 64:
                    pair[i] = r
        rows_by_arm = {"raw":raw, "pair":pair}
        start = time.monotonic()
        for channel in ("sites", "header"):
            rows_by_arm[channel] = [screen(r[channel], window) for r in group["rows"]]
        scores = {arm:metrics(rows,t) for arm,rows in rows_by_arm.items()}
        result.append(dict(target=t,training_seed=seed,sampling_seed=group["seed"],scores=scores,
                           generation_seconds=group["generation_seconds"],parsing_seconds=group["parsing_seconds"],
                           scoring_seconds=time.monotonic()-start))
    summary = {arm:{"mean":mean(g["scores"][arm]["distinct"] for g in result),
                    "replicates":[mean(g["scores"][arm]["distinct"] for g in result if g["training_seed"]==s) for s in range(3)],
                    "filled":sum(g["scores"][arm]["filled"] for g in result)}
               for arm in ("raw","pair","sites","header")}
    (OUT / "scores.json").write_text(json.dumps(dict(summary=summary,groups=result),indent=2,allow_nan=False))
    print(summary)


if __name__ == "__main__":
    run()
