"""Fit the remaining-mass network and then weight chemical decisions."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import torch

from mattune.crystal.model import CrystalTrainConfig, GrammarMask
from mattune.crystal.mp20 import CrystalVocab, DATA, ELEMENTS, load_split
from mattune.crystal.sampling import pad_batch
from mattune.provenance import provenance
from mattune.train.decoder import CountResidual, RemainingMass, digest, eligible, states

TRAIN_SHA = "133bab58dba02d316f9f91174839f17802dce648be4e8659d1a42b32b97fa01d"
TOKEN_SHA = "5414c6720dd251272a46934297bb0e5a33ffedb4bfa29ec52c13e4061451490f"


def training_rows():
    if digest(DATA / "mp20_train.csv") != TRAIN_SHA:
        raise ValueError("Expected the canonical MP-20 training CSV")
    rows = load_split("train")
    if len(rows) != 26910:
        raise ValueError("Unexpected number of preprocessed training rows")
    return rows


def weights(v,targets,valid,positive):
    g = GrammarMask(v)
    identity = g.el[targets] & valid
    # The first element is mandatory. Later elements contribute a continue decision.
    ratio = (g.cnt[targets] | (targets==v.index["<END_COMP>"]) | identity) & valid
    ratio[:,9] = False
    scales = []
    for family in (identity,ratio):
        scales.append(float(family.sum()/(family & positive[:,None]).sum()))
    a = identity * (positive[:,None]*scales[0]-1)
    b = ratio * (positive[:,None]*scales[1]-1)
    w = np.stack([a,b,identity],axis=-1).astype("float32")
    w[:,1:7,1] = (positive*len(positive)/positive.sum()-1)[:,None]
    return w


def objective(logits,targets,w,first,last):
    logp = logits.log_softmax(-1)
    nll = -logp.gather(-1,targets.unsqueeze(-1)).squeeze(-1).clamp_min(math.log(1e-30))
    # Condition the identity on continuation without assigning a stop penalty to it.
    is_element = w[:,:,2].bool()
    scores = torch.where(is_element[:,:,None],logits[:,:,first:last],0.)
    idx = (targets-first).clamp(0,last-first-1)
    identity = -scores.log_softmax(-1).gather(-1,idx.unsqueeze(-1)).squeeze(-1)
    identity = torch.where(is_element,identity,0.)
    ratio = nll-identity
    return (nll+w[:,:,0]*identity+w[:,:,1]*ratio).mean()


def prepare(vocab, rows, batch):
    encoded = [vocab.encode(row) for row in rows]
    labels = np.array([vocab.decode_density(seq) for seq in encoded], dtype=np.float32)
    tokens = pad_batch(encoded, vocab.index["<EOS>"])
    if sha256(tokens.tobytes()+labels.tobytes()).hexdigest() != TOKEN_SHA:
        raise ValueError("Training tokens or encoded densities do not match MP-20")
    grammar = GrammarMask(vocab)
    masks, valid = [], []
    for i in range(0, len(tokens), batch):
        part = tokens[i:i+batch]
        allowed = grammar.masks_for(part)[:,1:]
        valid.append(np.take_along_axis(allowed,part[:,1:,None],axis=-1).squeeze(-1))
        masks.append(np.packbits(allowed,axis=-1))
    valid = np.concatenate(valid)
    charges = states()
    positive = np.array([eligible(r.formula, charges) for r in rows])
    if positive.sum() != 6307 or (~valid).sum() != 1:
        raise ValueError("Unexpected chemical weighting or grammar masks")
    w = weights(vocab,tokens[:,1:],valid,positive)
    return tokens, labels, np.concatenate(masks), w


def optimize(model, cfg, device, arrays, prefix, channels=None):
    tokens, labels, packed, w = arrays
    vocab = model.vocab if channels is None else model.base.vocab
    model.train().to(device)
    if channels is None:
        rng = np.random.default_rng(cfg.seed)
        steps, warmup = cfg.steps, cfg.warmup
        optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.lr)
    else:
        rng = np.random.default_rng([927210,cfg.seed])
        steps, warmup = 800, 40
        optimizer = torch.optim.AdamW([{"params":model.base.parameters(),"lr":6e-5},
                                       {"params":[model.weight],"lr":.01}])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda i:min(1.,(i+1)/warmup))
    history = []
    for step in range(1,steps+1):
        idx = rng.integers(0,len(tokens),cfg.batch)
        x, d, p = [torch.from_numpy(a[idx]).to(device) for a in (tokens,labels,prefix)]
        allowed = np.unpackbits(packed[idx],axis=-1,count=len(vocab)).view(np.bool_)
        mask = torch.from_numpy(allowed).to(device)
        if channels is None:
            logits = model(x[:,:-1],d,p).masked_fill(~mask,-torch.inf)
            logp = logits.log_softmax(-1).gather(-1,x[:,1:,None])
            loss = -logp.clamp_min(math.log(1e-30)).mean()
        else:
            features = torch.from_numpy(channels[idx]).to(device)
            logits = model(x[:,:-1],d,p,features).masked_fill(~mask,-torch.inf)
            loss = objective(logits,x[:,1:],torch.from_numpy(w[idx]).to(device),
                             vocab.index["el:H"],vocab.index["cnt:1"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not (math.isfinite(loss.item()) and math.isfinite(norm.item())):
            raise ValueError(f"Nonfinite loss or gradient at step {step}")
        optimizer.step()
        scheduler.step()
        if step in (1,10) or step%100 == 0:
            history.append(dict(step=step,loss=loss.item(),grad_norm=norm.item()))
            print(history[-1],flush=True)
    return history


def train(seed,device,path):
    if path.exists():
        raise FileExistsError(path)
    meta = provenance()
    torch.set_num_threads(4)
    cfg = CrystalTrainConfig(seed=seed)
    v = CrystalVocab(ELEMENTS)
    arrays = prepare(v,training_rows(),cfg.batch)
    x,d = arrays[:2]
    torch.manual_seed(seed)
    base = RemainingMass(v,x.shape[1]+2,cfg,float(d.mean()),float(d.std()))
    prefix = base.feature(x[:,:-1],d)
    first = optimize(base,cfg,device,arrays,prefix)
    model = CountResidual(base.cpu())
    channels = model.channels(x[:,:-1],d)
    second = optimize(model,cfg,device,arrays,prefix,channels)
    record = dict(meta,train_config=asdict(cfg),train_sha256=TRAIN_SHA,tokens_sha256=TOKEN_SHA,
                  tokenizer=v.configuration(),max_len=x.shape[1],mean=float(d.mean()),sd=float(d.std()),
                  device=device,torch=str(torch.__version__),history=[first,second],
                  state=model.cpu().state_dict())
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream:
        torch.save(record,stream)


def load_network(path):
    record = torch.load(path,map_location="cpu",weights_only=True)
    cfg = CrystalTrainConfig(**record["train_config"])
    vocab = CrystalVocab(ELEMENTS)
    if (record["train_sha256"] != TRAIN_SHA or record["tokens_sha256"] != TOKEN_SHA or record["tokenizer"] != vocab.configuration()
        or [stage[-1]["step"] for stage in record["history"]] != [6000,800]):
        raise ValueError("Expected a completed two-stage MatTune checkpoint")
    base = RemainingMass(vocab,record["max_len"]+2,cfg,record["mean"],record["sd"])
    model = CountResidual(base)
    model.load_state_dict(record["state"])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite MatTune weights")
    return model.eval(), cfg


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, choices=(0,1,2))
    parser.add_argument("--steps", type=int, default=6000, choices=(6000,), help="Initial stage only")
    parser.add_argument("--device", choices=("mps","cuda","cpu"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.seed,args.device,args.out)


if __name__ == "__main__":
    cli()
