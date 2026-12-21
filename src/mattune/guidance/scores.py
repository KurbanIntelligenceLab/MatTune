"""Neutral completions and probabilistic charge, mass and volume scores."""
import json

import numpy as np
import torch

from mattune.crystal.channels import MASS_UNIT
from mattune.train.decoder import PRIOR, digest

STATES = PRIOR.with_name("oxidation_states_icsd24_counts.json")


class Completions:
    def __init__(self,model):
        self.v = model.base.vocab
        self.mass,self.z,self.count = model.base.mass,model.charge,model.base.count
        self.stop = self.v.index["<END_COMP>"]
        self.ids = [np.r_[np.flatnonzero(self.mass),self.stop],np.flatnonzero(self.count)]
        self.index = np.zeros(len(self.v),int)
        for group in self.ids:
            self.index[group] = np.arange(len(group))
        self.el = np.repeat(np.flatnonzero(self.z),16)
        self.n = np.tile(np.arange(1,17),len(self.el)//16)
        self.q = self.z[self.el]*self.n
        self.m = self.mass[self.el]*self.n
        self.groups = {q:np.flatnonzero(self.q==q) for q in np.unique(self.q)}
        self.cache = {}

    def suffixes(self,needed,h):
        key = needed,h
        if key not in self.cache:
            if h==1:
                a = np.flatnonzero(self.q==needed)
                table = self.m[a],self.el[a],self.n[a],np.zeros_like(a)
            else:
                blocks = [np.broadcast_arrays(a[:,None],self.groups[needed-q][None,:])
                          for q,a in self.groups.items() if needed-q in self.groups]
                if not blocks:
                    return None
                a,b = [np.concatenate([x.ravel() for x in cols]) for cols in zip(*blocks)]
                distinct = self.el[a]!=self.el[b]
                a,b = a[distinct],b[distinct]
                table = self.m[a]+self.m[b],self.el[a],self.n[a],self.el[b]
            order = table[0].argsort()
            self.cache[key] = tuple(x[order] for x in table)
        return self.cache[key]

    def features(self,completed,counts,pending,goal,horizons):
        kind = int(pending is not None)
        out = np.zeros((len(self.ids[kind]),2*horizons))
        if goal<=0 or not np.isfinite(goal) or not self.z[completed].all() or (kind and not self.z[pending]):
            return out
        remaining = goal-self.mass[completed]@counts
        needed = -self.z[completed]@counts
        width = .1*goal
        tol = 1e-12*goal
        if not kind and len(completed) and not needed and abs(remaining)<=width+tol:
            out[-1,:2] = 1,max(0.,1-abs(remaining)/width)
        for h in range(1,min(horizons,6-len(completed))+1):
            table = self.suffixes(needed,h)
            if table is None:
                continue
            m = table[0]
            lo = m.searchsorted(remaining-width-tol)
            hi = m.searchsorted(remaining+width+tol,side="right")
            if hi==lo:
                continue
            masses,e,n,f = (a[lo:hi] for a in table)
            valid = e==pending if kind else np.ones(len(e),bool)
            for old in completed:
                valid &= (e!=old)&(f!=old)
            next_idx = n[valid]-1 if kind else self.index[e[valid]]
            out[next_idx,2*h-2] = 1
            np.maximum.at(out[:,2*h-1],next_idx,1-np.abs(masses[valid]-remaining)/width)
        return out

    def rows(self,x,density,kind,horizons,last=False):
        v = self.v
        if x.shape[1]<10:
            return
        lengths = v.LEN_LO+(x[:,2:5]-v.index["len:0"]+.5)*(v.LEN_HI-v.LEN_LO)/v.N_LEN
        angles = v.ANG_LO+(x[:,5:8]-v.index["ang:0"]+.5)*(v.ANG_HI-v.ANG_LO)/v.N_ANG
        a,b,c = np.cos(np.radians(angles)).T
        volume = lengths.prod(axis=1)*np.sqrt(np.maximum(0.,1+2*a*b*c-a*a-b*b-c*c))
        goal = np.asarray(density)*volume/MASS_UNIT
        active = self.mass[x]>0 if kind else (self.count[x]>0)|(x==v.index["<COMP>"])
        if last:
            active[:,:-1] = False
        for i,j in zip(*np.nonzero(active)):
            completed = x[i,10:j+1-kind:2]
            counts = self.count[x[i,11:j+1:2]]
            pending = x[i,j] if kind else None
            yield i,j,self.features(completed,counts,pending,goal[i],horizons)


def convolve_charge(elements,counts,prior):
    """Sum independent element charges with a single state per species."""
    dist = np.ones(1)
    zero = 0
    for e,n in zip(elements,counts,strict=True):
        if e not in prior:
            return None
        z,p = prior[e]
        shifts = n*z
        kernel = np.zeros(int(shifts.max()-shifts.min())+1)
        kernel[shifts-shifts.min()] = p
        zero -= shifts.min()
        dist = np.convolve(dist,kernel)
    return dist,zero


def probability(dist,zero):
    return float(dist[zero]) if 0<=zero<len(dist) else 0.


class MultipleStates(Completions):
    def __init__(self,model):
        super().__init__(model)
        if digest(STATES) != "0c62295797931e658c53a5400c11974cf77833cd48bccb191cd76f6469ab1f21":
            raise ValueError("Expected SMACT 4.0.0 ICSD oxidation-state counts")
        raw = {}
        for row in json.loads(STATES.read_text()):
            z,k = row["oxidation_state"],row["results_count"]
            token = self.v.index.get("el:"+row["element"])
            if token is not None and z and k>5:
                raw.setdefault(token,{})[z] = k
        self.prior = {}
        indices, shifts, probs = [],[],[]
        for e,values in raw.items():
            z = np.array(list(values),int)
            p = np.array(list(values.values()),float)/sum(values.values())
            self.prior[e] = z,p
            indices.extend([self.index[e]]*len(z))
            shifts.extend(z)
            probs.extend(p)
        self.indices = np.array(indices)
        self.ns = np.arange(1,17)
        self.shifts = np.outer(shifts,self.ns)
        self.probs = np.array(probs)[:,None]
        self.masses = np.outer(self.mass[self.ids[0][:-1]],self.ns)

    def evidence(self,elements,counts,goal):
        out = np.zeros(len(self.ids[0]))
        if goal<=0 or not np.isfinite(goal):
            return out
        profile = convolve_charge(elements,counts,self.prior)
        if profile is None:
            return out
        dist,zero = profile
        remaining = goal-self.mass[elements]@counts
        if len(elements):
            out[-1] = probability(dist,zero)*max(0.,1-abs(remaining)/(.1*goal))
        if len(elements)<6:
            ix = zero-self.shifts
            valid = (ix>=0)&(ix<len(dist))
            joint = np.zeros(ix.shape)
            joint[valid] = dist[ix[valid]]
            prob = np.zeros_like(self.masses,dtype=float)
            np.add.at(prob,self.indices,self.probs*joint)
            prec = np.maximum(0.,1-np.abs(self.masses-remaining)/(.1*goal))
            out[:-1] = np.max(prob*prec,axis=1)
            out[self.index[elements]] = 0
        return out

    def features(self,completed,counts,pending,goal,horizons):
        f = super().features(completed,counts,pending,goal,horizons)
        if pending is not None:
            return f
        return np.column_stack((f,self.evidence(completed,counts,goal)))


def kernel(value,target,sigma):
    return np.exp(-.5*(np.log(value/target)/sigma)**2)


class JointScore(MultipleStates):
    def __init__(self,model,width,volume=None):
        super().__init__(model)
        self.width = width
        self.volumes = None
        if volume is not None:
            amounts,self.scatter = volume
            self.volumes = np.array([amounts[t[3:]] if t.startswith("el:") else 0. for t in self.v.tokens])
            self.added = np.outer(self.volumes[self.ids[0][:-1]],self.ns)

    def likelihood(self,mass,goal,estimated,volume):
        value = kernel(mass,goal,self.width)
        if self.volumes is not None:
            value *= kernel(estimated,volume,self.scatter)
        return value

    def score(self,e,n,pending,goal,volume):
        out = np.zeros(len(self.ids[int(pending is not None)]))
        if not (np.isfinite(goal) and goal>0 and np.isfinite(volume) and volume>0):
            return out
        profile = convolve_charge(e,n,self.prior)
        if profile is None:
            return out
        p,zero = profile
        mass = self.mass[e]@n
        estimate = self.volumes[e]@n if self.volumes is not None else None
        if pending is not None:
            if pending not in self.prior:
                return out
            z,w = self.prior[pending]
            ids = zero-np.outer(z,self.ns)
            joint = np.zeros_like(ids,float)
            valid = (ids>=0)&(ids<len(p))
            joint[valid] = p[ids[valid]]
            pred = estimate+self.volumes[pending]*self.ns if estimate is not None else None
            return (w@joint)*self.likelihood(mass+self.mass[pending]*self.ns,goal,pred,volume)
        if len(e):
            out[-1] = probability(p,zero)*self.likelihood(mass,goal,estimate,volume)
        if len(e)<6:
            ids = zero-self.shifts
            valid = (ids>=0)&(ids<len(p))
            joint = np.zeros_like(ids,float)
            joint[valid] = p[ids[valid]]
            q = np.zeros_like(self.masses,float)
            np.add.at(q,self.indices,self.probs*joint)
            pred = estimate+self.added if estimate is not None else None
            out[:-1] = (q*self.likelihood(mass+self.masses,goal,pred,volume)).max(axis=1)
            out[self.index[e]] = 0
        return out

    def rows(self,x,density,kind,horizons,last=False):
        self.density = float(density)
        yield from super().rows(x,density,kind,2,last=last)

    def features(self,completed,counts,pending,goal,horizons):
        f = super().features(completed,counts,pending,goal,2)
        signal = self.score(completed,counts,pending,goal,goal*MASS_UNIT/self.density)
        return np.column_stack((f,signal))


class GuidedDecoder(torch.nn.Module):
    def __init__(self,model,weights,pool):
        super().__init__()
        self.parent = model
        self.request = None
        self.pool = pool
        self.weights = tuple(np.asarray(w) for w in weights)
        if not all(np.isfinite(w).all() for w in self.weights):
            raise ValueError("Nonfinite composition coefficients")

    def forward(self,x):
        self.parent.request = self.request
        logits = self.parent(x)
        if x.shape[1]>=10:
            for kind,w in enumerate(self.weights):
                delta = np.zeros((len(x),len(self.pool.ids[kind])),np.float32)
                for i,j,f in self.pool.rows(x.cpu().numpy(),self.request,kind,len(w)//2,last=True):
                    delta[i] = f@w
                logits[:,-1,self.pool.ids[kind]] += torch.from_numpy(delta).to(x.device)
        return logits
