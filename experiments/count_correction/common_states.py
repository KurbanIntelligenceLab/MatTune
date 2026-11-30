from mattune.common.runs import output_directory, prepare_output
from mattune.common.paths import RESULTS, CHECKPOINTS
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
