from mattune.common.paths import REVISION_RESULTS, CHECKPOINTS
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


def main():
    out=REVISION_RESULTS / "paired-counts"
    metrics={}
    for file in sorted(out.glob("fresh-*.json.gz")):
        if file.name.endswith("-edits.json.gz"):
            continue
        with gzip.open(file,"rt") as stream:raw=json.load(stream)
        meta=raw["meta"]
        with gzip.open(file.with_name(file.name[:-8]+"-edits.json.gz"),"rt") as stream:edits=json.load(stream)
        target=meta["target"]
        records=raw["rows"]
        before=summary(records,target)
        for i,v in edits["edits"]:
            records[i]=v
        after=summary(records,target)
        for k,v in (("raw",before),("refined",after)):
            assert v["distinct_formula_sum"]/v["groups"]==edits["summary"][k]["variety"]
        by_arm=metrics.setdefault(str(meta["seed"]),{}).setdefault(meta["arm"],{})
        by_arm[str(target)]={"raw":before,"refined":after}
    assert len(metrics)==3 and all(len(a)==2 and all(len(ts)==10 for ts in a.values()) for a in metrics.values())
    temp=out/"shortlists.json.part"
    temp.write_text(json.dumps(metrics,separators=(",",":")))
    os.replace(temp,out/"shortlists.json")


if __name__=="__main__":
    main()
