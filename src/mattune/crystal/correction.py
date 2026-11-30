"""Single-count correction and paired fallback with frozen screening rules."""
from collections import Counter
from itertools import combinations
from math import gcd, isclose
import json
from importlib.resources import files
from mattune.crystal.channels import MASS_UNIT
from mattune.crystal.mp20 import ATOMIC_MASS
from mattune.crystal.screening import assess, chemistry

WINDOW = json.loads(files("mattune.crystal").joinpath("plausibility_reference.json").read_text())["payload"]["packing_window_angstrom3_per_atom"]

def refine(row, target, vocab, counts):
    if not row["decoded"]:
        return row
    old_density = row["density_g_cm3"]
    distance = abs(old_density-target)
    if .9*target <= old_density <= 1.1*target and all(row[k] for k in ("packing_pass","charge_balanced","electronegativity_ordered")):
        return row
    formula = row["formula_counts"]
    n_atoms = sum(formula.values())
    volume = row["volume_angstrom3"]
    options = []
    for el, old_count in formula.items():
        for delta in (-2,-1,1,2):
            new_count = old_count+delta
            n = n_atoms+delta
            if not 1 <= new_count <= vocab.N_CNT or n > 20:
                continue
            counts["count_alternatives"] += 1
            density = old_density+delta*ATOMIC_MASS[el]*MASS_UNIT/volume
            err = abs(density-target)
            if err+1e-12 >= distance or not 0 < density < 100:
                continue
            if WINDOW["lo_1pct"] <= volume/n <= WINDOW["hi_99pct"]:
                options.append((err,abs(delta),el,new_count,density))
    for err,_,el,new_count,density in sorted(options):
        new_formula = dict(formula)
        new_formula[el] = new_count
        divisor = gcd(*new_formula.values())
        reduced = tuple(sorted((k,v//divisor) for k,v in new_formula.items()))
        counts["extra_chemistry_calls"] += 1
        if not all(chemistry(reduced)):
            continue
        tokens = row["tokens"].copy()
        tokens[tokens.index(vocab.index["el:"+el])+1] = vocab.index[f"cnt:{new_count}"]
        updated = assess(tokens,vocab,WINDOW)
        assert updated["decoded"] and updated["formula_counts"]==new_formula
        assert all(updated[k] for k in ("packing_pass","charge_balanced","electronegativity_ordered"))
        assert isclose(updated["density_g_cm3"],density,rel_tol=1e-10)
        assert abs(updated["density_g_cm3"]-target)<distance
        counts["edits"] += 1
        return updated
    return row


def screened(x):
    return x["decoded"] and x["packing_pass"] and x["charge_balanced"] and x["electronegativity_ordered"]


def eligible(x, t, ceiling):
    return screened(x) and (x["density_g_cm3"]<=t if ceiling else .9*t<=x["density_g_cm3"]<=1.1*t)


DELTAS=(-2,-1,1,2)
PAIR_DELTAS=tuple((a,b) for a in DELTAS for b in DELTAS if abs(a)+abs(b)<=3)


def pick(raw, incumbent, t, vocab, stats, *, ceiling, paired):
    if not raw["decoded"] or eligible(incumbent,t,ceiling):
        return incumbent
    f=raw["formula_counts"]; n=sum(f.values())
    vol=raw["volume_angstrom3"]; rho=raw["density_g_cm3"]
    lo=.0 if ceiling else .9*t
    hi=t if ceiling else 1.1*t
    old_err=abs(incumbent["density_g_cm3"]-t)
    moves={}
    for el,count in f.items():
        scale=ATOMIC_MASS[el]*MASS_UNIT/vol
        moves[el]={d:d*scale for d in DELTAS if 1<=count+d<=vocab.N_CNT}
    options=[]
    def add(ds,delta_atoms,change):
        if n+delta_atoms>20:
            return
        stats["examined"]+=1
        density=rho+change
        if not lo<=density<=hi or not 0<density<100:
            return
        if not WINDOW["lo_1pct"]<=vol/(n+delta_atoms)<=WINDOW["hi_99pct"]:
            return
        size=sum(abs(d) for _,d in ds)
        err=abs(density-t)
        if not ceiling and err+1e-12>=old_err:
            return
        key=(size,abs(change),ds) if ceiling else (err,size,ds)
        options.append((key,ds,density))
    if paired:
        for el,other in combinations(sorted(f),2):
            u,v=moves[el],moves[other]
            for a,b in PAIR_DELTAS:
                if a in u and b in v:
                    add(((el,a),(other,b)),a+b,u[a]+v[b])
    else:
        for el,u in moves.items():
            for a,dx in u.items():
                add(((el,a),),a,dx)
    for _,ds,density in sorted(options):
        form=f.copy()
        for e,d in ds:form[e]+=d
        div=gcd(*form.values());reduced=tuple(sorted((e,k//div) for e,k in form.items()))
        stats["chemistry"]+=1
        if not all(chemistry(reduced)):continue
        ids=raw["tokens"].copy()
        for e,_ in ds:
            pos=ids.index(vocab.index["el:"+e])+1
            ids[pos]=vocab.index[f"cnt:{form[e]}"]
        choice=assess(ids,vocab,WINDOW)
        assert eligible(choice,t,ceiling) and choice["formula_counts"]==form
        assert isclose(density,choice["density_g_cm3"],rel_tol=1e-10)
        stats["changed"]+=1
        return choice
    return incumbent


def correct(row, target, vocab, *, ceiling=False, single_only=False, stats=None):
    """Return one corrected record per proposal, preserving qualifying proposals."""
    if stats is None:
        stats = Counter()
    first = pick(row, row, target, vocab, stats, ceiling=True, paired=False) if ceiling else refine(row, target, vocab, stats)
    return first if single_only else pick(row, first, target, vocab, stats, ceiling=ceiling, paired=True)
