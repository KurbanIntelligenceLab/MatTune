"""Screen and correct integer counts at fixed cell volume."""
from collections import Counter
from functools import lru_cache
from importlib.resources import files
from itertools import combinations, product
import json
from math import gcd, isfinite
from statistics import mean

from mattune.crystal.mp20 import ATOMIC_MASS
from mattune.crystal.plausibility_screen import _smact_screens
from mattune.crystal.channels import MASS_UNIT

STAGES = ("raw", "single", "paired")
DELTAS = (-2, -1, 1, 2)
SCREENS = ("charge_balanced", "electronegativity_ordered", "packing_pass")


WINDOW = {'lo_1pct': 8.919033410425, 'hi_99pct': 46.301696929933335}
COMMON = json.loads(files("mattune.crystal").joinpath("common-states-table.json").read_text())


@lru_cache(maxsize=None)
def chemistry(key):
    return _smact_screens(dict(key))


def common_balance(key):
    sums = {0}
    for element, n in key:
        sums = {s + n * z for s in sums for z in COMMON[element]}
    return 0 in sums


def assess(counts, volume, target):
    assert counts and isfinite(volume) and volume > 0
    assert all(n > 0 and int(n) == n for n in counts.values())
    mass = sum(ATOMIC_MASS[e] * n for e, n in counts.items())
    density = MASS_UNIT * mass / volume
    assert 0 < density < 100
    divisor = gcd(*counts.values())
    key = tuple(sorted((e, n // divisor) for e, n in counts.items()))
    vpa = volume / sum(counts.values())
    packed = WINDOW["lo_1pct"] <= vpa <= WINDOW["hi_99pct"]
    balanced, ordered = chemistry(key)
    band = .9 * target <= density <= 1.1 * target
    return dict(counts=counts, volume=volume, key=key, density=density, error=abs(density-target),
                screens=(balanced, ordered, packed), band=band, passed=band and packed and balanced and ordered)


def choose(raw, incumbent, target, size, stats):
    if raw is None or incumbent["passed"]:
        return incumbent
    options = []
    for elements in combinations(sorted(raw["counts"]), size):
        for deltas in product(DELTAS, repeat=size):
            distance = sum(map(abs, deltas))
            if distance > 3:
                continue
            edit = tuple(zip(elements, deltas))
            counts = raw["counts"].copy()
            for element, delta in edit:
                counts[element] += delta
            if min(counts.values()) < 1:
                continue
            stats["alternatives"] += 1
            vpa = raw["volume"] / sum(counts.values())
            if not WINDOW["lo_1pct"] <= vpa <= WINDOW["hi_99pct"]:
                continue
            rho = MASS_UNIT * sum(ATOMIC_MASS[e] * n for e, n in counts.items()) / raw["volume"]
            error = abs(rho-target)
            if not 0 < rho < 100 or error + 1e-12 >= incumbent["error"]:
                continue
            if size == 2 and not .9 * target <= rho <= 1.1 * target:
                continue
            options.append((error, distance, edit, counts))
    for _, _, _, counts in sorted(options):
        stats["chemistry_requests"] += 1
        candidate = assess(counts, raw["volume"], target)
        if all(candidate["screens"]):
            return candidate
    return incumbent


def metrics(rows):
    assert len(rows) == 64
    decoded = [r for r in rows if r is not None]
    hits = [r for r in decoded if r["passed"]]
    unique = {r["key"] for r in hits}
    best = [min((r["error"] for r in rows[i:i+16] if r), default=None) for i in range(0, 64, 16)]
    return dict(decoded=len(decoded), in_band=sum(r["band"] for r in decoded), passed=len(hits),
                distinct=len(unique), common=sum(map(common_balance, unique)),
                single_mae=mean(r["error"] for r in decoded) if decoded else None,
                best16=mean(x for x in best if x is not None) if any(x is not None for x in best) else None,
                empty16=best.count(None))


def replay(rows, target):
    stages = [rows]
    costs = {}
    edits = {}
    for size, stage in enumerate(STAGES[1:], 1):
        stats = Counter(alternatives=0, chemistry_requests=0)
        previous = stages[-1]
        updated = [choose(r, y, target, size, stats) for r, y in zip(rows, previous, strict=True)]
        edits[stage] = [[i, r["counts"]] for i, r in enumerate(updated) if r is not previous[i]]
        costs[stage] = dict(stats)
        stages.append(updated)
    scores = {name: metrics(records) for name, records in zip(STAGES, stages, strict=True)}
    return dict(scores=scores, edits=edits, cost=costs), stages


def correct(row, target, *, single_only=False):
    """Preserve failed attempts and return at most one candidate per proposal."""
    if not row["decoded"]:
        return row
    raw = assess(row["formula_counts"], row["volume_angstrom3"], target)
    chosen = choose(raw, raw, target, 1, Counter())
    if not single_only:
        chosen = choose(raw, chosen, target, 2, Counter())
    if chosen is raw:
        return row
    updated = {k:v for k,v in row.items() if k != "tokens"}
    updated.update(formula_counts=chosen["counts"], density_g_cm3=chosen["density"],
                   reduced_formula="".join(e + (str(n) if n > 1 else "") for e,n in chosen["key"]))
    updated.update(zip(SCREENS, chosen["screens"], strict=True))
    return updated
