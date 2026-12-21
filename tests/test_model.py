"""Causal decoding, chemistry weighting and training-only calibration."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("smact")

from mattune.crystal.model import CrystalTrainConfig, GrammarMask
from mattune.crystal.mp20 import Crystal, CrystalVocab, ELEMENTS
from mattune.guidance.fitting import objective as ranking
from mattune.guidance.scores import Completions, convolve_charge, probability
from mattune.guidance.volume import calibrate, partition
from mattune.train.conditioned import objective, weights
from mattune.train.decoder import CountResidual, RemainingMass


@pytest.fixture(scope="module")
def decoder():
    vocab = CrystalVocab(ELEMENTS)
    model = RemainingMass(vocab,28,CrystalTrainConfig(),5.,1.)
    return CountResidual(model).eval()


def test_count_feedback_and_causality(decoder):
    v = decoder.base.vocab
    assert sum(p.numel() for p in decoder.base.parameters()) == 5199732
    assert torch.count_nonzero(decoder.weight) == 0
    assert torch.count_nonzero(decoder.base.mass_embedding) == 0
    seq = v.encode(Crystal({"Na":1,"Cl":1},(5.,5.,5.),(90.,90.,90.),125.))
    d = v.decode_density(seq)
    tokens = np.array([seq,seq])
    tokens[1,13] = v.index["cnt:2"]
    mass = decoder.base.feature(tokens,d)
    assert not mass[:,:9].any()
    np.testing.assert_array_equal(mass[0,:13],mass[1,:13])
    assert abs(mass[0,13]) < 1e-6 and mass[1,13] < 0
    assert not mass[:,14:].any()
    channels = decoder.channels(tokens,d)
    np.testing.assert_allclose(channels[0,12,0],[1.,1.,1.])
    np.testing.assert_array_equal(channels[0],channels[1])


def test_neutral_completions(decoder):
    pool = Completions(decoder)
    cl,na = [pool.v.index[f"el:{e}"] for e in ("Cl","Na")]
    mass = pool.mass[cl]+pool.mass[na]
    f = pool.features(np.array([cl]),np.array([1]),None,mass,2)
    np.testing.assert_allclose(f[pool.index[na],:2],[1.,1.])
    assert not f[pool.index[cl]].any()
    assert not f[-1].any()
    prior = {cl:(np.array([-1]),np.array([1.])),na:(np.array([1,2]),np.array([.4,.6]))}
    assert probability(*convolve_charge([cl,na],[2,1],prior)) == pytest.approx(.6)
    assert convolve_charge([na,cl],[1,1],{na:prior[na]}) is None


def test_decision_weighting(decoder):
    v = decoder.base.vocab
    seq = v.encode(Crystal({"Na":1,"Cl":1},(5.,5.,5.),(90.,90.,90.),125.))
    x = np.array([seq,seq])
    labels = x[:,1:]
    legal = GrammarMask(v).masks_for(x)[:,1:]
    w = weights(v,labels,np.ones_like(labels,dtype=bool),np.array([True,False]))
    for channel,positions in ((0,[9,11]),(1,[1,2,3,4,5,6,10,11,12,13])):
        np.testing.assert_array_equal(w[0,positions,channel],np.ones(len(positions)))
        np.testing.assert_array_equal(w[1,positions,channel],-np.ones(len(positions)))
    assert not w[:,9,1].any()
    logits = torch.zeros(legal.shape).masked_fill(~torch.from_numpy(legal),-torch.inf)
    logits.requires_grad_()
    value = objective(logits,torch.from_numpy(labels),torch.from_numpy(w),v.index["el:H"],v.index["cnt:1"])
    value.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0].abs().max() > 0
    assert logits.grad[1].abs().max() < 1e-7


def test_ranking_gradient():
    rng = np.random.default_rng(47)
    anchor = [(np.array([[True,True,False]]),rng.normal(size=(1,3,4)),np.array([0])) for _ in range(2)]
    args = (anchor,rng.normal(size=(2,2,4)),np.array([.5,.5]))
    w = rng.normal(size=(2,4))
    direction = rng.normal(size=w.shape)
    _,grad,_ = ranking(w,*args)
    plus = ranking(w+1e-6*direction,*args)[0]
    minus = ranking(w-1e-6*direction,*args)[0]
    assert np.sum(grad*direction) == pytest.approx((plus-minus)/2e-6,abs=1e-7)


def test_calibration_keeps_formulas_together_and_excludes_diagnostics():
    rows = [SimpleNamespace(formula=f) for f in [{"Na":1,"Cl":1},{"Na":2,"Cl":2},{"Li":1}]]
    selected,base = partition(rows,1)
    assert all(set(row.formula) != set(rows[selected[0]].formula) for row in base)
    records = [dict(rank=i,completed=True,converged=True,geometry=True,volume=volume,
                    split="diagnostic" if i==2 else "calibration")
               for i,volume in enumerate((2,8,1e5))]
    adjusted,sigma = calibrate(rows,records,{"Na":1.,"Cl":1.,"Li":1.})
    assert adjusted["Li"] == pytest.approx(np.sqrt(2.))
    assert sigma == pytest.approx(np.log(2.)/np.sqrt(2.))
