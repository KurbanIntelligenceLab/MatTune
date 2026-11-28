"""Generate screened composition/cell proposals with a conditioned MatTune model."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from mattune.crystal.correction import WINDOW, correct
from mattune.crystal.model import CrystalTrainConfig, GrammarMask
from mattune.crystal.mp20 import CrystalVocab
from mattune.crystal.sampling import sample
from mattune.crystal.screening import assess
from mattune.train.conditioned import load_conditioned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--attempts", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--ceiling", action="store_true")
    parser.add_argument("--without-correction", action="store_true")
    parser.add_argument("--single-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("Target must be positive and finite.")
    if args.attempts < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error("Attempt and batch counts must be positive; seed must be nonnegative.")
    if args.output.exists():
        parser.error("Choose a new output path; existing results are not overwritten.")
    if args.without_correction and args.single_only:
        parser.error("Choose either no correction or single-count correction.")
    device = torch.device(args.device)
    model, checkpoint = load_conditioned(args.checkpoint, device)
    cfg = CrystalTrainConfig(**checkpoint["train_config"])
    cfg.density_target = model.request = args.target
    vocab = CrystalVocab(checkpoint["elements"], order=checkpoint["vocab_order"])
    grammar = GrammarMask(vocab, order=vocab.order)
    rng = np.random.default_rng(args.seed)
    raw = []
    while len(raw) < args.attempts:
        sequences, _ = sample(model, vocab, grammar, cfg, device, min(args.batch_size, args.attempts-len(raw)), use_mask=True, project_at_inference=False, max_len=checkpoint["max_len"]+2, rng=rng)
        raw.extend(assess(sequence, vocab, WINDOW) for sequence in sequences)
    rows = raw if args.without_correction else [correct(row, args.target, vocab, ceiling=args.ceiling, single_only=args.single_only) for row in raw]
    record = {"target": args.target, "ceiling": args.ceiling, "sampling_seed": args.seed, "training_seed": cfg.seed, "checkpoint_sha256": checkpoint["checkpoint_sha256"], "correction": "none" if args.without_correction else "single" if args.single_only else "paired", "raw_rows": raw, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(record, stream, allow_nan=False)


if __name__ == "__main__":
    main()
