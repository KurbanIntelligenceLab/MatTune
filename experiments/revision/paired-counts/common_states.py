from mattune.common.paths import REVISION_RESULTS, CHECKPOINTS
"""Secondary chemistry sensitivity. Score frozen proposals without changing them."""
from functools import lru_cache
import gzip
from importlib.metadata import version
import json
from pathlib import Path
from math import gcd
from os import replace

from pymatgen.core import Element
from shortlists import qualifies


@lru_cache(maxsize=None)
def ox(element):
    return tuple(Element(element).common_oxidation_states)


@lru_cache(maxsize=None)
def balanced(reduced):
    totals={0}
    for element,count in reduced:
        totals={total+state*count for total in totals for state in ox(element)}
    return 0 in totals


def check(rows,t):
    count=0
    for i in range(0,len(rows),64):
        passing=set()
        for x in rows[i:i+64]:
            if not qualifies(x,t):
                continue
            comp=x["formula_counts"]
            div=gcd(*comp.values())
            key=tuple(sorted((e,n//div) for e,n in comp.items()))
            if balanced(key):
                passing.add(x["reduced_formula"])
        count+=len(passing)
    return count/(len(rows)//64)


def main():
    r=REVISION_RESULTS / "paired-counts"
    assert balanced((("Cl",1),("Na",1))) and not balanced((("Cl",2),("Na",1)))
    out={}
    for p in sorted(r.glob("fresh-*.json.gz")):
        if "-edits." in p.name:continue
        with gzip.open(p,"rt") as f:base=json.load(f)
        m=base["meta"];rows=base["rows"]; t=m["target"]
        with gzip.open(p.with_name(p.name[:-8]+"-edits.json.gz"),"rt") as f:edits=json.load(f)
        raw=check(rows,t)
        for i,x in edits["edits"]:rows[i]=x
        refined=check(rows,t)
        assert raw<=edits["summary"]["raw"]["variety"] and refined<=edits["summary"]["refined"]["variety"] and refined>=raw
        out.setdefault(str(m["seed"]),{}).setdefault(m["arm"],{})[str(t)]={"raw":raw,"refined":refined}
    assert len(out)==3 and all(len(arms)==2 and all(len(ts)==10 for ts in arms.values()) for arms in out.values())
    temp=r/"common-states.json.part"
    temp.write_text(json.dumps({"pymatgen_core":version("pymatgen-core"),"outcomes":out,
                               "states_by_element":{e.symbol:list(ox(e.symbol)) for e in Element}},separators=(",",":")))
    replace(temp,r/"common-states.json")

if __name__=="__main__":
    main()
