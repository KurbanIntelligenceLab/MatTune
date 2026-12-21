"""Causal mass feedback and count logits for density-conditioned generation."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import smact
import torch
from torch import nn

from mattune.crystal.model import CrystalDecoder
from mattune.crystal.channels import MASS_UNIT
from mattune.crystal.mp20 import ATOMIC_MASS


PRIOR = Path(smact.__file__).parent / "data/oxidation_states_icsd24_common.txt"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def states():
    if digest(PRIOR) != "f37fa454218879e1574acdc670d379510f5cbc1178e420cc2ac5523d9b16c9bd":
        raise ValueError("Expected the SMACT 4.0.0 ICSD common-state file")
    rows = [s.split() for s in PRIOR.read_text().splitlines() if s.strip() and not s.startswith("#")]
    assert all(len(r)<=2 for r in rows)
    return {e:int(z) for e,z in (r for r in rows if len(r)==2)}


def eligible(formula,charges):
    return all(e in charges for e in formula) and sum(n*charges[e] for e,n in formula.items())==0


class RemainingMass(CrystalDecoder):
    def __init__(self, vocab, max_len, cfg, mean, sd):
        super().__init__(len(vocab), max_len, cfg)
        self.density_embedding = nn.Linear(1, cfg.d_model, bias=False)
        self.register_buffer("density_mean", torch.tensor(float(mean)))
        self.register_buffer("density_sd", torch.tensor(float(sd)))
        self.request = None
        self.mass_embedding = nn.Parameter(torch.zeros(cfg.d_model))
        self.vocab = vocab
        self.mass = np.array([ATOMIC_MASS[t[3:]] if t.startswith("el:") else 0. for t in vocab.tokens])
        self.count = np.array([int(t[4:]) if t.startswith("cnt:") else 0 for t in vocab.tokens])

    def feature(self, ids, density):
        """Position j predicts j+1 using only tokens through j."""
        v = self.vocab
        out = np.zeros(ids.shape, dtype=np.float32)
        if ids.shape[1] <= 9:
            return out
        lengths = v.LEN_LO + (ids[:, 2:5] - v.index["len:0"] + .5) * (v.LEN_HI-v.LEN_LO) / v.N_LEN
        angles = v.ANG_LO + (ids[:, 5:8] - v.index["ang:0"] + .5) * (v.ANG_HI-v.ANG_LO) / v.N_ANG
        a, b, c = np.cos(np.radians(angles)).T
        volume = lengths.prod(axis=1) * np.sqrt(np.maximum(1-a*a-b*b-c*c+2*a*b*c, 0.))
        target = np.asarray(density, dtype=np.float64).reshape(-1) * volume / MASS_UNIT
        added = self.mass[ids[:, 8:-1]] * self.count[ids[:, 9:]]
        residual = target[:, None] - np.cumsum(added, axis=1)
        active = (volume[:, None] > 0) & (np.cumsum(ids[:, 9:] == v.index["<END_COMP>"], axis=1) == 0)
        out[:, 9:] = np.where(active, np.arcsinh(residual), 0.)
        return out

    def forward(self, x, density=None, prefix=None):
        if density is None:
            if self.request is None:
                raise ValueError("Missing density request")
            density = torch.full((len(x),), float(self.request), device=x.device, dtype=torch.float32)
        if prefix is None:
            feature = self.feature(x.cpu().numpy(), density.detach().cpu().numpy())
            prefix = torch.from_numpy(feature).to(x.device)
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        first = h[:, :1] + self.density_embedding(((density-self.density_mean)/self.density_sd)[:, None])[:, None]
        h = torch.cat((first, h[:, 1:]), dim=1) + prefix.unsqueeze(-1) * self.mass_embedding
        mask = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device)
        return self.head(self.blocks(h, mask=mask, is_causal=True))


class CountResidual(torch.nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base = base
        self.request = None
        self.first = base.vocab.index["cnt:1"]
        self.weight = torch.nn.Parameter(torch.zeros(3))
        z = states()
        self.charge = np.array([z.get(s[3:],0) if s.startswith("el:") else 0 for s in base.vocab.tokens])
        self.counts = np.arange(1,17)
        assert all(base.vocab.index[f"cnt:{n}"]==self.first+n-1 for n in self.counts)

    def channels(self,ids,density):
        v = self.base.vocab
        out = np.zeros((*ids.shape,16,3),dtype=np.float32)
        if ids.shape[1]<=10:
            return out
        lengths = v.LEN_LO+(ids[:,2:5]-v.index["len:0"]+.5)*(v.LEN_HI-v.LEN_LO)/v.N_LEN
        angles = v.ANG_LO+(ids[:,5:8]-v.index["ang:0"]+.5)*(v.ANG_HI-v.ANG_LO)/v.N_ANG
        a,b,c = np.cos(np.radians(angles)).T
        volume = lengths.prod(axis=1)*np.sqrt(np.maximum(0.,1+2*a*b*c-a*a-b*b-c*c))
        target = volume*np.asarray(density,dtype=np.float64).reshape(-1)/MASS_UNIT
        el = self.base.mass[ids]>0
        i,j = np.nonzero(el & (target[:,None]>0))
        prev = np.zeros_like(ids)
        prev[:,1:] = ids[:,:-1]
        count = self.base.count[ids]
        mass = np.cumsum(self.base.mass[prev]*count,axis=1)[i,j,None]
        charge = np.cumsum(self.charge[prev]*count,axis=1)[i,j,None]
        known = np.cumsum(el & (self.charge[ids]==0),axis=1)[i,j,None]==0
        pending = ids[i,j,None]
        goal = target[i,None]
        m = 1/(1+np.abs(mass+self.base.mass[pending]*self.counts-goal)/(.1*goal))
        q = known/(1+np.abs(charge+self.charge[pending]*self.counts))
        out[i,j] = np.stack((m,q,m*q),axis=-1)
        return out

    def forward(self,x,density=None,prefix=None,features=None):
        self.base.request = self.request
        logits = self.base(x,density,prefix)
        if x.shape[1]<=10:
            return logits
        if features is None:
            d = self.request if density is None else density.detach().cpu().numpy()
            features = torch.from_numpy(self.channels(x.cpu().numpy(),d)).to(x.device)
        offset = (features*self.weight).sum(-1)
        return torch.cat((logits[:,:,:self.first],logits[:,:,self.first:self.first+16]+offset,
                          logits[:,:,self.first+16:]),dim=-1)
