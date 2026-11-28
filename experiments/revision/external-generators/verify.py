"""Verify the complete benchmark independently from saved candidates on the rented host."""
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import mean

from mattune.crystal.mp20 import ATOMIC_MASS
from mattune.crystal.plausibility_screen import _smact_screens
from pymatgen.core import Composition, Element

from mattune.common.paths import REVISION_RESULTS, CHECKPOINTS
ROOT = REVISION_RESULTS / "external-generators"
PAIRS = ROOT.parent / "paired-counts"
WINDOW = json.loads((PAIRS / "plausibility_reference.json").read_text())["payload"]["packing_window_angstrom3_per_atom"]
MASSES = dict(ATOMIC_MASS)


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


@lru_cache(None)
def chemistry(formula):
    return all(_smact_screens(dict(formula)))


def formula_cell(obj, target):
    if "error" in obj:
        return False, False, None
    counts = obj["counts"]
    total = sum(counts.values())
    vol = float(obj["volume"])
    for e in counts:
        if e not in MASSES:
            MASSES[e] = float(Element(e).atomic_mass)
    density = sum(MASSES[e]*v for e,v in counts.items()) / vol * 1.6605390666
    if not 0 < density < 100:
        return False, False, None
    band = 0.9*target <= density <= 1.1*target
    if not (band and WINDOW["lo_1pct"] <= vol/total <= WINDOW["hi_99pct"]):
        return True, band, None
    ratios = {e:Fraction(n / min(counts.values())).limit_denominator(10000) for e,n in counts.items()}
    mult = math.lcm(*(r.denominator for r in ratios.values()))
    key = tuple(sorted((e,int(v*mult)) for e,v in ratios.items()))
    return True, band, key if chemistry(key) else None


def inspect(group, obj):
    t = group["target"]
    keys = []
    for row in obj:
        keys.append(formula_cell(row,t))
    n = len({hit for _,_,hit in keys if hit is not None})
    return dict(decoded=sum(a for a,_,_ in keys),in_band=sum(b for _,b,_ in keys),
                passed=sum(key is not None for _,_,key in keys),distinct=n,filled=int(n>=5))


def verify():
    results = json.loads((ROOT / "scores.json").read_text())
    parsed = load(ROOT / "parsed.json.gz")
    by_input = {(r["seed"],r["target"]):r for r in parsed}
    assert len(results["groups"]) == len(by_input) == 30
    formula_disagreement = density_disagreement = 0
    common = 0
    raw_strings = []
    for g in results["groups"]:
        t = g["target"]
        source = by_input[g["sampling_seed"],t]
        text = load(ROOT/"raw"/f"s{g['sampling_seed']}-t{t:g}.json.gz")
        assert (text["weight_sha256"],text["condition"],len(text["cifs"])) == (
            "d7e1442d2798fd0ce172afd91aac3f4b31905e037e047f3b8889eac05c878136",
            [round(t/25.494,4),0.0],64)
        raw_strings.append(hashlib.sha256("\n".join(text["cifs"]).encode()).hexdigest())
        for arm in ("sites","header"):
            assert inspect(g,[r[arm] for r in source["rows"]]) == g["scores"][arm]
        for cif, r in zip(text["cifs"],source["rows"],strict=True):
            if "error" not in r["header"]:
                comp = Composition(re.search(r"(?m)^data_(\S+)",cif)[1]).get_el_amt_dict()
                assert comp == r["header"]["counts"]
                columns = dict(re.findall(r"(?m)^_cell_(length_[abc]|angle_alpha|angle_beta|angle_gamma)\s+(\S+)",cif))
                cosines = [math.cos(math.radians(float(columns["angle_"+k]))) for k in ("alpha","beta","gamma")]
                a,b,c = cosines
                volume = math.prod(float(columns["length_"+k]) for k in "abc")*math.sqrt(1 + 2*a*b*c - a*a-b*b-c*c)
                assert math.isclose(volume,r["header"]["volume"],rel_tol=1e-6)
            left, right = r["sites"],r["header"]
            if "error" not in left and "error" not in right:
                common += 1
                f1,f2 = Composition(left["counts"]),Composition(right["counts"])
                formula_disagreement += int(not f1.fractional_composition.almost_equals(f2.fractional_composition,rtol=1e-6,atol=1e-6))
                density_disagreement += int(not math.isclose(float(f1.weight)/left["volume"],float(f2.weight)/right["volume"],rel_tol=.01))
        prefix = PAIRS/f"replicate-s{g['training_seed']}-t{t:g}-off"
        pooled = load(Path(str(prefix)+".json.gz"))["rows"][:64]
        deltas = load(Path(str(prefix)+"-changes.json.gz"))["deltas"]
        single, pair = dict(deltas["single"]), dict(deltas["pair"])
        adjusted = [pair.get(i,single.get(i,row)) for i,row in enumerate(pooled)]
        for arm,rows in (("raw",pooled),("pair",adjusted)):
            items = [{"counts":r["formula_counts"], "volume":r["volume_angstrom3"]} if r["decoded"] else {"error":"missing"} for r in rows]
            assert inspect(g,items) == g["scores"][arm]
    assert len(set(raw_strings)) == 30
    summary = {}
    for arm in ("raw","pair","sites","header"):
        groups=results["groups"]
        summary[arm] = {"by_target":{str(t):mean(r["scores"][arm]["distinct"] for r in groups if r["target"]==t) for t in sorted({r["target"] for r in groups})},
                        "total":{k:sum(r["scores"][arm][k] for r in groups) for k in ("decoded","in_band","passed","distinct","filled")}}
        assert results["summary"][arm]["mean"] == summary[arm]["total"]["distinct"]/30
        assert results["summary"][arm]["filled"] == summary[arm]["total"]["filled"]
    out = {"agreed_on_all_120_method_batches":True,"final_source_sha256":hashlib.sha256((ROOT/"scores.json").read_bytes()).hexdigest(),
           "structure_and_header_both_parsed":common,"composition_disagreements":formula_disagreement,"density_disagreements_over_one_percent":density_disagreement,
           "arms":summary}
    assert out == json.loads((ROOT/"audit.json").read_text()), "Saved audit differs"
    print(out)


if __name__ == "__main__":
    verify()
