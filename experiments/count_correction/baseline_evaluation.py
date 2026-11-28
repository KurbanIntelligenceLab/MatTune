from mattune.common.runs import output_directory, prepare_output
from mattune.common.paths import RESULTS, CHECKPOINTS
"""Paired, GPU-only inference using the frozen MLST optional-experiment protocol."""
import fcntl
import gzip
import hashlib
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from mattune.crystal.model import CrystalTrainConfig, CrystalVocab, GrammarMask
from hybrid_sampling import sample
from mattune.crystal.screening import assess
from mattune.train.conditioned import load_conditioned

HERE = Path(__file__).resolve().parent
OUT = output_directory("count_correction")
TARGETS = (1.5, 2., 3., 5., 6.317, 8., 10., 13., 16., 20.)
STREAM = {"pilot": 926151, "confirmation": 926152}
ATTEMPTS = {"pilot": 512, "confirmation": 4096}
NAMES = {0.: "off", .5: "half", 1.: "full"}
WINDOW = json.loads((RESULTS / "count_correction/plausibility_reference.json").read_text())["payload"]["packing_window_angstrom3_per_atom"]
DEVICE = torch.device("cuda:0")


def encode(path, data):
    temp = path.with_suffix(path.suffix + ".part")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temp, "wt") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
    os.replace(temp, path)


def endpoints(rows, target):
    errors, distinct = [], []
    for i in range(0, len(rows), 16):
        values = [abs(x["density_g_cm3"] - target) for x in rows[i:i+16] if x["decoded"]]
        if values:
            errors.append(min(values))
    for i in range(0, len(rows), 64):
        distinct.append(len({x["reduced_formula"] for x in rows[i:i+64] if x["decoded"]
                             and x["charge_balanced"] and x["electronegativity_ordered"] and x["packing_pass"]
                             and .9 * target <= x["density_g_cm3"] <= 1.1 * target}))
    return {"mae": mean(errors), "variety": mean(distinct), "empty_groups": len(rows)//16-len(errors),
            "decode_failures": sum(not x["decoded"] for x in rows)}


def run_seed(phase, seed, strengths):
    model, ck = load_conditioned(CHECKPOINTS / f"conditioned-{seed}.pt", DEVICE)
    expected = json.loads((RESULTS / "count_correction/checkpoint_hashes.json").read_text())
    assert ck["checkpoint_sha256"] == expected[f"conditioned-{seed}.pt"]
    cfg = CrystalTrainConfig(**ck["train_config"])
    assert cfg.seed == seed and cfg.steps == 6000 and cfg.order == "cell_first" and cfg.expected_atoms == 10.4
    assert next(model.parameters()).device == DEVICE
    vocab = CrystalVocab(ck["elements"], order=ck["vocab_order"])
    grammar = GrammarMask(vocab, order=vocab.order)
    scores = {NAMES[a]: [] for a in strengths}
    for target in TARGETS:
        model.request = cfg.density_target = target
        for a in strengths:
            arm = NAMES[a]
            path = OUT / f"{phase}-s{seed}-t{target:g}-{arm}.json.gz"
            meta = {"phase": phase, "seed": seed, "target": target, "strength": a, "stream": STREAM[phase],
                    "n": ATTEMPTS[phase], "weights": ck["checkpoint_sha256"], "device": torch.cuda.get_device_name(),
                    "smact": version("smact"), "bundle": (HERE/"source.sha256").read_text().strip()}
            if path.exists():
                with gzip.open(path, "rt") as fin:
                    saved = json.load(fin)
                assert saved["meta"] == meta and len(saved["rows"]) == meta["n"]
                score = saved["endpoints"]
            else:
                rng = np.random.default_rng([STREAM[phase], seed, *np.asarray(target, dtype="<f8").tobytes()])
                rows, diagnostics = [], []
                start = time.monotonic()
                for _ in range(meta["n"]//64):
                    tokens, diag = sample(model, vocab, grammar, cfg, DEVICE, 64, use_mask=True,
                                          project_at_inference=(a != 0), projection_strength=a,
                                          max_len=ck["max_len"]+2, rng=rng)
                    rows.extend(assess(seq, vocab, WINDOW) for seq in tokens)
                    diagnostics.append(diag)
                assert len(rows) == meta["n"]
                score = endpoints(rows, target)
                encode(path, {"meta": meta, "rows": rows, "endpoints": score, "diagnostics": diagnostics,
                              "seconds": time.monotonic()-start})
            scores[arm].append(score)
            print(phase, seed, target, arm, score, flush=True)
    return {arm: {"mae": mean(x["mae"] for x in entries), "variety": mean(x["variety"] for x in entries),
                  "empty_groups": sum(x["empty_groups"] for x in entries),
                  "decode_failures": sum(x["decode_failures"] for x in entries)} for arm,entries in scores.items()}


def main():
    prepare_output(OUT)
    OUT.mkdir(exist_ok=True)
    lock = (OUT/"worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert torch.cuda.is_available() and version("smact")=="4.0.0"
    assert math.isclose(torch.tensor(2.,device=DEVICE).square().item(),4.)
    pilot = run_seed("pilot", 0, [0., .5, 1.])
    base = pilot["off"]
    eligible = [a for a in (.5, 1.) if pilot[NAMES[a]]["mae"] <= .9*base["mae"]
                and pilot[NAMES[a]]["variety"] >= base["variety"]]
    winner = min(eligible,key=lambda a:(pilot[NAMES[a]]["mae"],a)) if eligible else None
    decision = {"pilot": pilot, "selected_strength": winner}
    encode(OUT/"decision.json",decision)
    print("Development decision",decision,flush=True)
    if winner is not None:
        decision["confirmation"] = {s:run_seed("confirmation",s,[0.,winner]) for s in (0,1,2)}
    encode(OUT/"complete.json",decision)


if __name__ == "__main__":
    main()
