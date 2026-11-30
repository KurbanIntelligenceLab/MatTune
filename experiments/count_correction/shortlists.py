from mattune.common.runs import output_directory, prepare_output
from mattune.common.paths import RESULTS, CHECKPOINTS
"""Describe the returned near-target shortlists using paired complete batches."""
import gzip
import json
import os
from pathlib import Path


def qualifies(row,target):
    return row["decoded"] and .9*target <= row["density_g_cm3"] <= 1.1*target and (
        row["charge_balanced"] and row["electronegativity_ordered"] and row["packing_pass"])


def summary(samples,target):
    element_sets, formulas, hits, filled = 0, 0, 0, 0
    for start in range(0,len(samples),64):
        group=[s for s in samples[start:start+64] if qualifies(s,target)]
        distinct=len({s["reduced_formula"] for s in group})
        formulas+=distinct
        element_sets+=len({tuple(sorted(s["formula_counts"])) for s in group})
        filled+=distinct>=5
        hits+=len(group)
    return dict(groups=len(samples)//64,distinct_formula_sum=formulas,element_set_sum=element_sets,
                five_slot_groups=filled,qualifying_draws=hits)
