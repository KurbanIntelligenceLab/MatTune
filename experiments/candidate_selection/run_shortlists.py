"""Generate and evaluate fresh, paired shortlists. Run after installing mattune."""
from __future__ import annotations

import argparse
import math
import statistics
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from mattune.common.artifacts import emit, load
from mattune.crystal.generated_plausibility import sequences_to_items
from mattune.crystal.mp20 import CrystalVocab
from mattune.crystal.plausibility_screen import _smact_screens
from mattune.crystal.retarget import load_checkpoint
from mattune.train.train_crystal import CrystalTrainConfig, GrammarMask, sample


from mattune.crystal.screening import assess, chemistry, summarize


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = load("plausibility_reference", args.reference_dir)
    window = reference["payload"]["packing_window_angstrom3_per_atom"]
    runs = []
    seeds = set()
    training_settings = None
    for path in args.checkpoint:
        model, ck = load_checkpoint(path, device)
        cfg = CrystalTrainConfig(**ck["train_config"])
        settings = {k: v for k, v in ck["train_config"].items() if k != "seed"}
        if cfg.seed in seeds or (training_settings is not None and settings != training_settings):
            raise ValueError("Use independent training seeds with otherwise matched training settings.")
        if ck["vocab_order"] != "cell_first":
            raise ValueError("The candidate-shortlist experiment requires a cell-first checkpoint.")
        training_settings = settings
        seeds.add(cfg.seed)
        vocab = CrystalVocab(ck["elements"], order=ck["vocab_order"])
        grammar = GrammarMask(vocab, order=ck["vocab_order"])
        groups = []
        for target in args.targets:
            cfg.density_target = target
            for arm in ("unguided", "guided"):
                # Both arms start each batch with the same random stream.
                rng = np.random.default_rng([args.sampling_seed, cfg.seed, *np.float64(target).tobytes()])
                chemistry.cache_clear()
                rows = []
                start = time.perf_counter()
                while len(rows) < args.attempts:
                    size = min(args.batch_size, args.attempts - len(rows))
                    sequences, _ = sample(model, vocab, grammar, cfg, device, size, use_mask=True,
                                          project_at_inference=arm == "guided", max_len=ck["max_len"] + 2, rng=rng)
                    rows.extend(assess(seq, vocab, window) for seq in sequences)
                groups.append({"target_g_cm3": target, "arm": arm,
                               "generation_and_screening_seconds": time.perf_counter() - start,
                               "outcomes": {rule: summarize(rows, target, rule)
                                            for rule in ("mass_ceiling", "target_band_10pct")},
                               "attempt_records": rows})
        runs.append({"training_seed": cfg.seed, "checkpoint": path.name,
                     "checkpoint_sha256": ck["checkpoint_sha256"], "tokenizer": ck["tokenizer"],
                     "groups": groups})

    comparisons = []
    if not args.pilot:
        for target in args.targets:
            for rule in ("mass_ceiling", "target_band_10pct"):
                differences = {}
                for run_record in runs:
                    vals = {g["arm"]: g["outcomes"][rule]["mean_distinct_hits_per_1000"]
                            for g in run_record["groups"] if g["target_g_cm3"] == target}
                    differences[str(run_record["training_seed"])] = vals["guided"] - vals["unguided"]
                comparisons.append({"target_g_cm3": target, "rule": rule, "guided_minus_unguided": differences,
                                    "mean": statistics.mean(differences.values()),
                                    "seed_sd": statistics.stdev(differences.values())})
    return emit(args.out.stem, {"runs": runs, "paired_comparisons": comparisons,
                                "packing_window_angstrom3_per_atom": window,
                                "reference_sha256": reference["payload_sha256"]},
                config={"pilot": args.pilot, "targets_g_cm3": args.targets, "attempts_per_arm": args.attempts,
                        "batch_size": args.batch_size, "sampling_seed": args.sampling_seed, "device": str(device),
                        "shortlist_size": 5, "target_band_relative_tolerance": 0.10},
                seeds=sorted(seeds), script=Path(__file__).name, results_dir=args.out.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--reference-dir", type=Path, default=Path("results"))
    parser.add_argument("--targets", type=float, nargs="+", default=[3.0])
    parser.add_argument("--attempts", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sampling-seed", type=int, default=41)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Run a one-checkpoint workflow check.")
    args = parser.parse_args()
    if len(args.checkpoint) != (1 if args.pilot else 3):
        parser.error("Supply one checkpoint for a pilot or three for the primary comparison.")
    if args.batch_size < 1 or args.attempts < (1 if args.pilot else 1000) or args.sampling_seed < 0:
        parser.error("Check the attempt count, positive batch size and nonnegative sampling seed.")
    if len(set(args.targets)) != len(args.targets) or not all(math.isfinite(t) and t > 0 for t in args.targets):
        parser.error("Density requests must be unique, finite and positive.")
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a new JSON output path.")
    print(run(args))
