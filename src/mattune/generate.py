"""Generate composition and cell proposals, optionally correcting counts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from mattune.crystal.correction import correct
from mattune.crystal.model import GrammarMask
from mattune.crystal.sampling import sample
from mattune.crystal.screening import assess
from mattune.guidance.scores import Completions, GuidedDecoder, JointScore
from mattune.provenance import provenance
from mattune.train.conditioned import TRAIN_SHA, load_network
from mattune.train.decoder import digest


def load_model(checkpoint, guidance, device="cpu", *, setting="calibrated"):
    """Attach shared guidance to a fully trained decoder."""
    if setting not in ("control", "precision", "unscaled", "calibrated"):
        raise ValueError("Unknown guidance setting")
    record = json.loads(Path(guidance).read_text())
    if record["train_sha256"] != TRAIN_SHA:
        raise ValueError("Guidance fit used a different training split")
    settings = record["settings"]
    network, cfg = load_network(checkpoint)
    weights = np.asarray(settings["completion"])
    if weights.shape != (2,4):
        raise ValueError("Expected two sets of four completion coefficients")
    if setting == "control":
        pool = Completions(network)
    else:
        volume = None if setting == "precision" else (settings[setting],settings["scatter"])
        pool = JointScore(network,settings["width"],volume)
        element,count = weights
        joint = settings["joint"][setting]
        weights = (np.r_[element,settings["multi"],joint],np.r_[count,joint])
    model = GuidedDecoder(network,weights,pool).to(device).eval()
    model.cfg = cfg
    model.seed = cfg.seed
    return model


def draw(model, target, attempts, rng):
    """Preserve every attempt and use the evaluation batch size of 64."""
    if not math.isfinite(target) or target <= 0 or attempts < 1:
        raise ValueError("Expected a finite positive target and at least one attempt")
    model.request = model.cfg.density_target = target
    vocab = model.pool.v
    grammar = GrammarMask(vocab)
    device = next(model.parameters()).device
    rows = []
    for start in range(0, attempts, 64):
        sequences,_ = sample(model,vocab,grammar,model.cfg,device,min(64,attempts-start),
                             max_len=model.parent.base.pos.num_embeddings,rng=rng)
        rows.extend(assess(sequence,vocab) for sequence in sequences)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--guidance",type=Path,required=True)
    parser.add_argument("--target",type=float,required=True)
    parser.add_argument("--attempts",type=int,default=64)
    parser.add_argument("--seed",type=int,default=41,help="Sampling seed")
    parser.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--without-correction",action="store_true")
    group.add_argument("--single-only",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    if args.seed < 0 or args.attempts < 1 or not math.isfinite(args.target) or args.target <= 0:
        parser.error("Use a nonnegative seed, positive attempt count and finite positive target.")
    torch.set_num_threads(3)
    model = load_model(args.checkpoint,args.guidance,args.device)
    raw = draw(model,args.target,args.attempts,np.random.default_rng(args.seed))
    rows = raw if args.without_correction else [
        correct(row,args.target,single_only=args.single_only) for row in raw]
    record = dict(provenance(),target=args.target,training_seed=model.seed,sampling_seed=args.seed,
                  checkpoint_sha256=digest(args.checkpoint),guidance_sha256=digest(args.guidance),
                  device=args.device,torch=str(torch.__version__),raw_rows=raw,rows=rows,
                  correction="none" if args.without_correction else "single" if args.single_only else "paired")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(record,stream,allow_nan=False)


if __name__ == "__main__":
    main()
