"""Evaluate density-control conditions using the frozen sampling protocol."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np
import torch

from mattune.common.paths import ROOT, RESULTS
from mattune.common.artifacts import load
from mattune.crystal.model import CrystalTrainConfig, CrystalVocab, GrammarMask
from mattune.crystal.mp20 import ATOMIC_MASS
from mattune.crystal.retarget import load_checkpoint
from mattune.crystal.sampling import sample
from mattune.crystal.screening import assess, chemistry, summarize

from mattune.common.config import experiment_config
CONFIG = experiment_config("density_control")
TARGETS = CONFIG["targets"]
from mattune.common.runs import output_directory, prepare_output
OUT = output_directory("density_control")
PROTOCOL = CONFIG["frozen_protocol_sha256"]  # Identifier of the protocol used for saved evidence.


def write_result(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        stream.flush()
        os.fsync(stream.fileno())
        temp = Path(stream.name)
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


class MassCutoffGrammar(GrammarMask):
    def __init__(self, vocab, cutoff):
        super().__init__(vocab, order=vocab.order)
        self.heavy = [i for i, token in enumerate(vocab.tokens)
                      if token.startswith("el:") and ATOMIC_MASS[token[3:]] > cutoff]

    def masks_for(self, ids):
        allowed = super().masks_for(ids)
        allowed[:, :, self.heavy] = False
        return allowed


def best(rows, target):
    errors = [abs(r["density_g_cm3"] - target) if r["decoded"] else None for r in rows]
    winners = []
    for i in range(0, len(rows), 16):
        block = [e for e in errors[i:i + 16] if e is not None]
        winners.append(min(block) if block else None)
    return {"best_of_16_mae": statistics.mean(x for x in winners if x is not None)
            if any(x is not None for x in winners) else None,
            "groups": len(winners), "empty_groups": winners.count(None),
            "single_mae": statistics.mean(x for x in errors if x is not None)
            if any(x is not None for x in errors) else None,
            "failed_attempts": errors.count(None)}


def evaluate(model, ck, arm, target, cutoff, development, device, window):
    cfg = CrystalTrainConfig(**ck["train_config"])
    cfg.density_target = target
    vocab = CrystalVocab(ck["elements"], order=ck["vocab_order"])
    grammar = (MassCutoffGrammar(vocab, cutoff) if arm == "cutoff"
               else GrammarMask(vocab, order=vocab.order))
    stream = CONFIG["development_sampling_seed"] if development else CONFIG["confirmation_sampling_seed"]
    rng = np.random.default_rng([stream, cfg.seed, *np.asarray(target, dtype="<f8").tobytes()])
    attempts = 1000 if development else CONFIG["attempts"]
    if arm == "conditioned":
        model.request = target
    chemistry.cache_clear()
    rows = []
    start = time.perf_counter()
    while len(rows) < attempts:
        sequences, _ = sample(model, vocab, grammar, cfg, device, min(64, attempts - len(rows)),
                              use_mask=True, project_at_inference=arm == "guided",
                              max_len=ck["max_len"] + 2, rng=rng)
        rows.extend(assess(seq, vocab, window) for seq in sequences)
    seconds = time.perf_counter() - start
    result = {"protocol_sha256": PROTOCOL, "arm": arm, "target": target, "cutoff": cutoff,
              "training_seed": cfg.seed, "checkpoint_sha256": ck["checkpoint_sha256"],
              "sampling_seed": stream, "n": len(rows), "device": str(device),
              "torch_threads": torch.get_num_threads(), "seconds": seconds,
              "attempt_records": rows}
    if not development:
        result.update(best(rows, target))
    if target == 3:
        result["ceiling"] = summarize(rows, target, "mass_ceiling")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["development", "confirm"])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=["guided", "unguided", "cutoff", "conditioned"],
                   default=["unguided", "guided", "cutoff"])
    p.add_argument("--targets", type=float, nargs="+", default=TARGETS)
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = p.parse_args()
    prepare_output(OUT)
    device = torch.device(args.device)
    ck_path = args.checkpoint
    if "conditioned" in args.arms:
        if args.arms != ["conditioned"] or args.stage == "development":
            p.error("Use a conditioned checkpoint in its own confirmation call.")
        from mattune.train.conditioned import load_conditioned
        model, ck = load_conditioned(ck_path, device)
    else:
        model, ck = load_checkpoint(ck_path, device)
    cfg = CrystalTrainConfig(**ck["train_config"])
    if cfg.steps != 6000 or cfg.seed not in (0, 1, 2) or cfg.order != "cell_first":
        p.error("Use a completed protocol-matched checkpoint.")
    if "conditioned" not in args.arms and (cfg.arm not in ("projected", "A3") or cfg.density_target != 5):
        p.error("The projection controls require a projected density-5 checkpoint.")
    if any(target not in TARGETS for target in args.targets):
        p.error("Choose targets from the frozen confirmation grid.")
    window = load("plausibility_reference", ROOT/"results")["payload"]["packing_window_angstrom3_per_atom"]
    if args.stage == "development":
        if ck["train_config"]["seed"] != 0:
            p.error("Cutoff development uses the released checkpoint only.")
        scores = []
        for cutoff in (24, 48, 80, 120):
            dest = OUT / "cutoff_development" / f"mass-{cutoff}.json"
            if dest.exists():
                row = json.loads(dest.read_text())
                assert row["protocol_sha256"] == PROTOCOL and row["checkpoint_sha256"] == ck["checkpoint_sha256"]
            else:
                row = evaluate(model, ck, "cutoff", 3., cutoff, True, device, window)
                write_result(dest, row)
            scores.append((row["ceiling"]["unique_reduced_formulas"], cutoff))
            print("development", scores[-1], flush=True)
        decision = {"protocol_sha256": PROTOCOL, "scores": scores, "cutoff": max(scores)[1]}
        dest = OUT / "cutoff_development/decision.json"
        if not dest.exists():
            write_result(dest, decision)
        else:
            assert json.loads(dest.read_text())["cutoff"] == decision["cutoff"]
        return
    for target in args.targets:
        for arm in args.arms:
            if arm == "cutoff" and target != 3:
                continue
            cutoff = None
            if arm == "cutoff":
                frozen = json.loads((RESULTS / "density_control/cutoff_development/decision.json").read_text())
                assert frozen["protocol_sha256"] == PROTOCOL
                cutoff = frozen["cutoff"]
            dest = OUT / "confirmation" / f"seed-{ck['train_config']['seed']}" / f"{arm}-{target:g}.json"
            if dest.exists():
                old = json.loads(dest.read_text())
                assert old["protocol_sha256"] == PROTOCOL and old["checkpoint_sha256"] == ck["checkpoint_sha256"] and old["n"] == 4096
                continue
            row = evaluate(model, ck, arm, target, cutoff, False, device, window)
            write_result(dest, row)
            print(dest.name, row["best_of_16_mae"], row["seconds"], flush=True)


if __name__ == "__main__":
    main()
