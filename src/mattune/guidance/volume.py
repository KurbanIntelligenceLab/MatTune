"""Partition MP-20 by reduced formula and calibrate elemental volumes."""
from hashlib import sha256
import json
import math
from statistics import mean, stdev

import numpy as np

from mattune.crystal.mp20 import ELEMENTS


def fingerprint(value):
    return sha256(json.dumps(value,separators=(",",":")).encode()).hexdigest()


def ratio(row):
    d = math.gcd(*row.formula.values())
    return tuple(sorted((e,n//d) for e,n in row.formula.items()))


def partition(rows,n):
    unique = {}
    for i,r in enumerate(rows):
        unique.setdefault(ratio(r),i)
    keys = sorted(unique,key=fingerprint)[:n]
    omitted = set(keys)
    return [unique[k] for k in keys],[r for r in rows if ratio(r) not in omitted]


def split(rows):
    selected, base = partition(rows,96)
    if fingerprint(selected) != "90d407c32668285b7c73f1baf8cd33a85ea6e32c263c9d9af95769ec8b2598da" or len(base) != 26805:
        raise ValueError("Volume calibration split mismatch")
    return [rows[i] for i in selected],base


def estimate(rows,symbols):
    from scipy.optimize import lsq_linear
    index = {k:i for i,k in enumerate(symbols)}
    x = np.zeros((len(rows),len(symbols)))
    y = np.array([r.volume/r.n_atoms for r in rows])
    for i,r in enumerate(rows):
        for e,n in r.formula.items():
            x[i,index[e]] = n/r.n_atoms
    assert np.isfinite(y).all() and (y>0).all()
    design = np.vstack((x,np.eye(len(symbols))))
    target = np.r_[y,np.full(len(symbols),y.mean())]
    fit = lsq_linear(design,target,bounds=(np.finfo(float).eps*y.mean(),np.inf),method="bvls")
    assert fit.success and np.isfinite(fit.x).all() and np.min(fit.x)>0
    return dict(zip(symbols,fit.x.tolist(),strict=True))


def predict(row,v):
    return sum(v[e]*n for e,n in row.formula.items())


def usable(r):
    return r["completed"] and r["converged"] and r["geometry"]


def calibrate(rows,records,v):
    residuals = [math.log(r["volume"]/predict(rows[r["rank"]],v))
                 for r in records if r["split"]=="calibration" and usable(r)]
    if len(residuals)<2 or not all(map(math.isfinite,residuals)) or stdev(residuals)<=0:
        raise ValueError("Volume calibration requires at least two valid, distinct log residuals")
    scale = math.exp(mean(residuals))
    return {k:scale*x for k,x in v.items()},stdev(residuals)


def reconstruct(rows, records):
    selected, base = split(rows)
    if len(records) != 96:
        raise ValueError("Expected 96 calibration and diagnostic records")
    for i,row in enumerate(records):
        if (row["rank"],row["split"],row["seed"]) != (i,"calibration" if i<72 else "diagnostic",i%3):
            raise ValueError(f"Calibration row mismatch at rank {i}")
        if row["completed"]:
            if not math.isfinite(row["volume"]) or row["volume"] <= 0:
                raise ValueError("Invalid relaxed volume")
            if row["converged"] != (row["force"]<.05) or row["geometry"] != (row["shortest"]>=.5):
                raise ValueError("Calibration validity mismatch")
    raw = estimate(base,ELEMENTS)
    adjusted,sigma = calibrate(selected,records,raw)
    return raw,adjusted,sigma
