from mattune.common.runs import output_directory, prepare_output
from mattune.common.paths import RESULTS, CHECKPOINTS
"""Three-seed evaluation of the one-count incumbent and paired-count fallback."""
import fcntl
import gzip
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

import experiment as vol
from baseline_evaluation import TARGETS, encode, endpoints
from mattune.crystal.mp20 import ELEMENTS, CrystalVocab
from common_states import balanced, ox
from mattune.crystal.correction import pick, eligible
from mattune.crystal.correction import refine
from mattune.crystal.screening import chemistry

HERE=Path(__file__).resolve().parent
OUT=output_directory("count_correction")


def group_stats(rows,t,k,ceiling=False):
    sizes=[]; families=[]; strict=[]; fill=0
    for i in range(0,len(rows)-k+1,k):
        hits=[x for x in rows[i:i+k] if eligible(x,t,ceiling)]
        formulas={x["reduced_formula"] for x in hits}
        sizes.append(len(formulas));fill+=len(formulas)>=5
        families.append(len({tuple(sorted(x["formula_counts"])) for x in hits}))
        passes=set()
        for x in hits:
            form=x["formula_counts"];div=math.gcd(*form.values())
            if balanced(tuple(sorted((e,n//div) for e,n in form.items()))):
                passes.add(x["reduced_formula"])
        strict.append(len(passes))
    assert sizes
    return {"yield":mean(sizes),"families":mean(families),"strict":mean(strict),
            "filled":fill,"groups":len(sizes),"k":k}


def snapshot(rows,t,ceiling=False):
    out=group_stats(rows,t,64,ceiling)
    if ceiling:out["per1000"]=group_stats(rows,t,1000,True)["yield"] if len(rows)>=1000 else None
    else:out.update(best16=endpoints(rows,t)["mae"])
    return out


def changed(before,after):
    return [[i,v] for i,v in enumerate(after) if v is not before[i]]


def readpool(src,phase,seed,t,arm,vocab):
    stem=f"{phase}-s{seed}-t{t:g}-{arm}"
    path=src/(stem+".json.gz")
    with gzip.open(path,"rt") as f:pool=json.load(f)
    records=pool["rows"];n=len(records);meta=pool["meta"]
    assert n==(512 if phase=="pilot" else 4096)
    assert (meta["target"],meta["seed"],meta["arm"],meta["stream"])==(t,seed,arm,927161 if phase=="pilot" else 929181)
    dest=OUT/(stem+"-changes.json.gz")
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if dest.exists():
        with gzip.open(dest,"rt") as f:old=json.load(f)
        assert old["source_sha256"]==digest
        return old["metrics"]
    counts=Counter();counts2=Counter();chemistry.cache_clear()
    begin=time.monotonic()
    single=[refine(x,t,vocab,counts) for x in records]
    first=time.monotonic()
    pair=[pick(x,y,t,vocab,counts2,ceiling=False,paired=True) for x,y in zip(records,single)]
    end=time.monotonic()
    g=pool["seconds"];one_t=g+first-begin;two_t=one_t+end-first
    k=max(64,math.floor(64*two_t/one_t))
    assert k<=n
    result={"n":n,"single":snapshot(single,t),"pair":snapshot(pair,t),
            "timing":{"generation":g,"single_increment":first-begin,"pair_increment":end-first},
            "matched_time_single":group_stats(single,t,k),"counts":[dict(counts),dict(counts2)]}
    assert result["pair"]["yield"]>=result["single"]["yield"] and result["pair"]["best16"]<=result["single"]["best16"]+1e-12
    diffs={"single":changed(records,single),"pair":changed(single,pair)}
    if t==3:
        c1=Counter();c2=Counter();chemistry.cache_clear();c0=time.monotonic()
        a=[pick(x,x,t,vocab,c1,ceiling=True,paired=False) for x in records]
        c_mid=time.monotonic()
        b=[pick(x,y,t,vocab,c2,ceiling=True,paired=True) for x,y in zip(records,a)]
        c_end=time.monotonic()
        ceil_k=max(64,math.floor(64*(g+c_end-c0)/(g+c_mid-c0)))
        result["ceiling"]={name:snapshot(rows,t,True) for name,rows in [('raw',records),('old_point',single),('single',a),('pair',b)]}
        result["ceiling"].update(matched_time_single=group_stats(a,t,ceil_k,True), timings=[g,c_mid-c0,c_end-c_mid], counts=[dict(c1),dict(c2)])
        diffs.update(ceiling_single=changed(records,a),ceiling_pair=changed(a,b))
    encode(dest,{"source_sha256":digest,"metrics":result,"deltas":diffs})
    print(phase,seed,t,arm,round(result["single"]["yield"],2),round(result["pair"]["yield"],2),flush=True)
    return result


def main():
    prepare_output(OUT)
    OUT.mkdir(exist_ok=True)
    lock=(OUT/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available()
    assert vol.OUT==OUT
    table=json.loads((RESULTS / "count_correction/lookup.json").read_text())
    assert hashlib.sha256((RESULTS / "count_correction/lookup.json").read_bytes()).hexdigest()=="247463964dd3d8be11a6f96820456c878739370f45d15da0305307404e4e2d4c"
    from mattune.common.config import experiment_config
    config = experiment_config("count_correction")
    assert config["sampling_seed"] == 929181 and config["attempts"] == 4096
    assert config["training_seeds"] == [0, 1, 2] and config["targets"] == list(TARGETS)
    vocab=CrystalVocab(ELEMENTS);vol.STREAM["replicate"]=config["sampling_seed"];vol.ATTEMPTS["replicate"]=config["attempts"]
    grid=tuple(TARGETS)
    pilot={str(t):readpool(RESULTS / "count_correction/development_pools","pilot",0,t,"off",vocab) for t in grid}
    encode(OUT/"development.json",pilot)
    seeds={}
    for seed in (0,1,2):
        perseed={}
        for arm,targets in [("off",grid),("lookup",(20.,))]:
            vol.TARGETS=targets
            vol.run_seed("replicate",seed,(arm,),table)
            perseed[arm]={str(t):readpool(OUT,"replicate",seed,t,arm,vocab) for t in targets}
        seeds[seed]=perseed;encode(OUT/f"seed-{seed}.json",perseed)
    encode(OUT/"common-states-table.json",{e:list(ox(e)) for e in ELEMENTS})
    encode(OUT/"complete.json",seeds)


if __name__=="__main__":
    main()
