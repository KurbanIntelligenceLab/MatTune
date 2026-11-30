from mattune.common.runs import output_directory, prepare_output
from mattune.common.paths import RESULTS, CHECKPOINTS
"""Volume-decile lookup, held-out atom-count check, and gated RTX 5090 sampling."""
import fcntl
import gzip
import hashlib
import json
import time
from bisect import bisect_right
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch

from mattune.crystal.model import CrystalTrainConfig, GrammarMask
from mattune.crystal.mp20 import CrystalVocab, ELEMENTS, DATA, parse_cif
from mattune.crystal.generated_plausibility import sequences_to_items
from mattune.crystal.sampling import sample as original_sample
from mattune.crystal.channels import _mass_budget as original_budget
from volume_channels import _mass_budget as adapted_budget
from volume_sampling import sample as adapted_sample
from baseline_evaluation import encode, endpoints, TARGETS, ATTEMPTS, WINDOW, DEVICE
from mattune.crystal.screening import assess
from mattune.train.conditioned import load_conditioned

HERE = Path(__file__).resolve().parent
OUT = output_directory("count_correction")
STREAM = {"pilot": 927161, "confirmation": 927162}
SPLIT_SHA = {"train":"133bab58dba02d316f9f91174839f17802dce648be4e8659d1a42b32b97fa01d",
             "val":"7b5f4085464b3eac9fd2123acee97ec372214004ce7e983b535b33395abc3e29"}


def load_cells(split, vocab):
    path = DATA / f"mp20_{split}.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SPLIT_SHA[split]
    df = pd.read_csv(path, usecols=["cif", "material_id"])
    ids, volumes, counts, cases = [], [], [], []
    for row in df.itertuples(index=False):
        crystal = parse_cif(row.cif)
        if crystal is None:
            continue
        seq = vocab.encode(crystal)
        items, _ = sequences_to_items([seq], vocab)
        if not items:
            continue
        _, volume, count = items[0]
        assert volume > 0 and count > 0
        ids.append(row.material_id)
        volumes.append(volume)
        counts.append(count)
        if split == "val" and len(cases) < 64:
            cases.append((seq, volume))
    return ids, np.asarray(volumes), np.asarray(counts), cases, len(df)


def predict_count(table, volume):
    return table["means"][bisect_right(table["volume_edges_A3"], volume)]


def check_prefixes(cases, vocab, table):
    cfg = CrystalTrainConfig()
    cfg.atom_count_lookup = lambda v: predict_count(table, v)
    for seq, volume in cases:
        # Beginning of the composition, then immediately after its first count.
        start = seq.index(vocab.index["<COMP>"]) + 1
        emitted = int(vocab.tokens[seq[start+1]][4:])
        for end, used in [(start, 0), (start+2, emitted)]:
            prefix = np.asarray([seq[:end]])
            old_mass, old_slots = original_budget(prefix, vocab, cfg)
            new_mass, new_slots = adapted_budget(prefix, vocab, cfg)
            assert np.array_equal(old_mass, new_mass)
            assert np.isclose(old_slots[0], max(1, 10.4-used))
            assert np.isclose(new_slots[0], max(1, predict_count(table, volume)-used))


def fit_and_validate():
    vocab = CrystalVocab(ELEMENTS)
    train_ids, x, y, _, n_raw = load_cells("train", vocab)
    assert len(x) == 26910
    edges = np.quantile(x, np.arange(1,10)/10)
    bins = np.searchsorted(edges, x, side="right")
    sizes = np.bincount(bins, minlength=10)
    assert np.all(np.diff(edges)>0) and min(sizes)>0
    means = np.bincount(bins, weights=y, minlength=10) / sizes
    table = {"volume_edges_A3":edges.tolist(), "means":means.tolist(), "train_bin_sizes":sizes.tolist(),
             "train_records":len(y), "raw_train_records":n_raw, "split_sha256":SPLIT_SHA}
    encode(OUT/"lookup.json",table)
    val_ids, v, n, cases, raw_val = load_cells("val",vocab)
    assert not set(train_ids).intersection(val_ids)
    bins = np.searchsorted(edges, v, side="right")
    estimates = means[bins]
    assert all(e==predict_count(table,t) for e,t in zip(estimates,v))
    check_prefixes(cases,vocab,table)
    fixed_mae = float(np.abs(n-10.4).mean())
    new_mae = float(np.abs(n-estimates).mean())
    validation = {"fixed_mae":fixed_mae, "lookup_mae":new_mae, "pass":new_mae<fixed_mae,
                  "usable_val":len(n), "raw_val":raw_val, "checked_prefixes":2*len(cases)}
    encode(OUT/"held-out.json.gz",{"id":val_ids,"volume_A3":v.tolist(),"n_atoms":n.tolist()})
    encode(OUT/"validation.json", validation)
    print("validation",validation,flush=True)
    return table, validation


def run_seed(phase, seed, arms, table):
    model, ck = load_conditioned(CHECKPOINTS/f"conditioned-{seed}.pt", DEVICE)
    expected = json.loads((RESULTS / "count_correction/checkpoint_hashes.json").read_text())
    assert ck["checkpoint_sha256"] == expected[f"conditioned-{seed}.pt"]
    cfg = CrystalTrainConfig(**ck["train_config"])
    assert cfg.seed == seed and cfg.steps==6000 and cfg.order=="cell_first" and cfg.expected_atoms==10.4
    assert next(model.parameters()).device == DEVICE
    cfg.atom_count_lookup = lambda v: predict_count(table,v)
    vocab = CrystalVocab(ck["elements"],order=ck["vocab_order"])
    grammar = GrammarMask(vocab,order=vocab.order)
    scores = {a:[] for a in arms}
    for target in TARGETS:
        model.request = cfg.density_target = target
        for arm in arms:
            path = OUT/f"{phase}-s{seed}-t{target:g}-{arm}.json.gz"
            meta = {"phase":phase,"seed":seed,"target":target,"arm":arm,"stream":STREAM[phase],
                    "n":ATTEMPTS[phase],"weights":ck["checkpoint_sha256"],"device":torch.cuda.get_device_name(),
                    "bundle":(HERE/"source.sha256").read_text().strip(),"smact":version("smact")}
            if path.exists():
                with gzip.open(path, "rt") as stream:
                    saved = json.load(stream)
                assert saved["meta"]==meta and len(saved["rows"])==meta["n"]
                score = saved["endpoints"]
            else:
                sampler = adapted_sample if arm == "lookup" else original_sample
                rng = np.random.default_rng([STREAM[phase],seed,*np.asarray(target,dtype="<f8").tobytes()])
                rows, diag = [], []
                start = time.monotonic()
                for _ in range(meta["n"]//64):
                    seqs, stats = sampler(model,vocab,grammar,cfg,DEVICE,64,use_mask=True,
                                          project_at_inference=arm!="off",max_len=ck["max_len"]+2,rng=rng)
                    rows.extend(assess(seq,vocab,WINDOW) for seq in seqs)
                    diag.append(stats)
                assert len(rows)==meta["n"]
                score = endpoints(rows,target)
                encode(path,{"meta":meta,"rows":rows,"endpoints":score,"diagnostics":diag,"seconds":time.monotonic()-start})
            scores[arm].append(score)
            print(phase,seed,target,arm,score,flush=True)
    return {arm:{"mae":mean(x["mae"] for x in rows),"variety":mean(x["variety"] for x in rows),
                 "empty_groups":sum(x["empty_groups"] for x in rows),"decode_failures":sum(x["decode_failures"] for x in rows)}
            for arm,rows in scores.items()}


def main():
    prepare_output(OUT)
    OUT.mkdir(exist_ok=True)
    lock=(OUT/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available() and version("smact")=="4.0.0"
    assert torch.ones(1,device=DEVICE).item()==1.
    table, validation = fit_and_validate()
    result = {"validation":validation,"confirmation_triggered":False}
    if validation["pass"]:
        pilot = run_seed("pilot",0,("off","fixed","lookup"),table)
        passed = pilot["lookup"]["mae"] <= .9*pilot["off"]["mae"] and pilot["lookup"]["variety"] >= pilot["off"]["variety"]
        result.update(pilot=pilot,confirmation_triggered=passed)
        encode(OUT/"decision.json",result)
        print("pilot decision",result,flush=True)
        if passed:
            result["confirmation"] = {s:run_seed("confirmation",s,("off","lookup"),table) for s in (0,1,2)}
    encode(OUT/"complete.json",result)


if __name__=="__main__":
    main()
