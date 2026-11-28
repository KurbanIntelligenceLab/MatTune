"""Train the observed-density baseline using the published cell-first architecture."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from mattune.common.artifacts import file_sha256
from mattune.crystal.model import CrystalDecoder, CrystalTrainConfig, GrammarMask
from mattune.crystal.mp20 import CrystalVocab, ELEMENTS, load_split
from mattune.crystal.sampling import pad_batch


class DensityDecoder(CrystalDecoder):
    """Add one continuous, standardized density embedding to the BOS token."""
    def __init__(self, vocab, max_len, cfg, mean, sd):
        super().__init__(vocab, max_len, cfg)
        self.density_embedding = nn.Linear(1, cfg.d_model, bias=False)
        self.register_buffer("density_mean", torch.tensor(float(mean)))
        self.register_buffer("density_sd", torch.tensor(float(sd)))
        self.request = None

    def forward(self, x, density=None):
        if density is None:
            if self.request is None:
                raise ValueError("An explicit density request is required.")
            density = torch.full((x.shape[0],), self.request, device=x.device, dtype=torch.float32)
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        feature = ((density - self.density_mean) / self.density_sd).reshape(-1, 1)
        first = h[:, :1] + self.density_embedding(feature).unsqueeze(1)
        h = torch.cat((first, h[:, 1:]), dim=1)
        causal = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device)
        return self.head(self.blocks(h, mask=causal, is_causal=True))


def load_conditioned(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = CrystalTrainConfig(**ck["train_config"])
    if cfg.arm != "density_conditioned" or ck["step"] != cfg.steps:
        raise ValueError("Expected completed observed-density checkpoint")
    vocab = CrystalVocab(ck["elements"], order=ck["vocab_order"])
    assert vocab.configuration() == ck["tokenizer"]
    model = DensityDecoder(len(vocab), ck["max_len"] + 2, cfg, ck["mean"], ck["sd"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ck["checkpoint_sha256"] = file_sha256(path)
    return model, ck


def main(args):
    cfg = CrystalTrainConfig(arm="density_conditioned", seed=args.seed, steps=args.steps)
    device = torch.device(args.device)
    data = load_split("train")
    vocab = CrystalVocab(ELEMENTS, order=cfg.order)
    grammar = GrammarMask(vocab, order=cfg.order)
    encoded = [vocab.encode(c) for c in data]
    labels = np.array([vocab.decode_density(s) for s in encoded], dtype=np.float32)
    assert np.isfinite(labels).all() and np.all(labels > 0)
    tokens = pad_batch(encoded, vocab.index["<EOS>"])
    # Precompute the teacher-forcing masks. Pack bits so all examples fit in memory.
    arrays = []
    masked_target_count = 0
    for start in range(0, len(data), 128):
        x = tokens[start:start + 128]
        masks = grammar.masks_for(x)[:, 1:]
        supported = np.take_along_axis(masks, x[:, 1:, None], axis=-1)
        masked_target_count += int((~supported).sum())
        arrays.append(np.packbits(masks, axis=-1))
    packed = np.concatenate(arrays)
    del arrays
    mean = float(labels.mean())
    sd = float(labels.std())
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = DensityDecoder(len(vocab), tokens.shape[1]+2, cfg, mean, sd).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: min(1., (n+1)/cfg.warmup))
    common = {"train_config": asdict(cfg), "mean": mean, "sd": sd,
              "max_len": tokens.shape[1], "tokenizer": vocab.configuration(), "vocab_order": cfg.order,
              "elements": list(ELEMENTS), "parameters": sum(p.numel() for p in model.parameters()),
              "n_train": len(data), "grammar_masked_training_targets": masked_target_count,
              "train_input_sha256": hashlib.sha256(tokens.tobytes()+labels.tobytes()).hexdigest()}
    dest = args.out.resolve()
    dest.parent.mkdir(exist_ok=True, parents=True)
    resume = dest.with_suffix(".resume.pt")
    if dest.exists():
        raise FileExistsError(dest)
    step = 0
    if resume.exists():
        prev = torch.load(resume, map_location="cpu", weights_only=True)
        if prev["train_config"] != asdict(cfg) or prev["train_input_sha256"] != common["train_input_sha256"]:
            raise ValueError("Resume file has different training inputs or settings")
        model.load_state_dict(prev["state_dict"])
        opt.load_state_dict(prev["optimizer"])
        sched.load_state_dict(prev["scheduler"])
        rng.bit_generator.state = json.loads(prev["rng"])
        step = prev["step"]
    start_time = time.monotonic()
    print("training", json.dumps({**asdict(cfg),"n_train":len(data),"device":str(device),"start_step":step}),flush=True)
    for i in range(step+1, cfg.steps+1):
        idx = rng.integers(0,len(data),cfg.batch)
        x = torch.from_numpy(tokens[idx]).to(device)
        d = torch.from_numpy(labels[idx]).to(device)
        allowed = np.unpackbits(packed[idx], axis=-1, count=len(vocab)).view(np.bool_)
        logits = model(x[:, :-1], d).masked_fill(~torch.from_numpy(allowed).to(device),float("-inf"))
        # As in the projected objective, a grammar-excluded target has a finite
        # constant loss and zero gradient. Keep its example in the training split.
        target_logp = logits.log_softmax(dim=-1).gather(-1, x[:, 1:, None])
        loss = -target_logp.clamp_min(math.log(1e-30)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(loss).item() or not torch.isfinite(norm).item():
            raise ValueError(f"Nonfinite training at step {i}")
        opt.step()
        sched.step()
        if i == step+1 or i % 100 == 0 or i == cfg.steps:
            print(i, "loss", round(loss.item(),6), "elapsed", round(time.monotonic()-start_time,1),flush=True)
        if i % 250 == 0 or i == cfg.steps:
            record = {**common,"state_dict":{k:v.cpu() for k,v in model.state_dict().items()},
                      "step":i,"last_loss":loss.item()}
            path = dest if i == cfg.steps else resume
            if path == resume:
                record.update(optimizer=opt.state_dict(), scheduler=sched.state_dict(), rng=json.dumps(rng.bit_generator.state))
            tmp = path.with_suffix(".writing")
            torch.save(record,tmp)
            os.replace(tmp,path)
    print("completed",dest,flush=True)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[0,1,2])
    parser.add_argument("--steps",type=int,default=6000)
    parser.add_argument("--device",choices=["cpu","mps","cuda"],required=True)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())


if __name__ == "__main__":
    cli()
