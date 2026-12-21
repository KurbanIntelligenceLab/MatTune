"""Learn shared preferences from MP-20 training rows."""
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp, ndtri

from mattune.crystal.channels import MASS_UNIT
from mattune.crystal.model import GrammarMask
from mattune.crystal.sampling import pad_batch
from mattune.guidance.scores import Completions, JointScore, MultipleStates, convolve_charge, probability
from mattune.guidance.volume import reconstruct
from mattune.train.decoder import eligible, states


def perturbations(pool, elements, counts):
    """Enumerate one-count changes at the common midpoint mass for a fixed decoded cell."""
    if len(elements) > 6 or not pool.z[elements].all() or pool.z[elements] @ counts:
        return
    masses = pool.mass[elements]
    mass = masses @ counts
    for j, count in enumerate(counts):
        for n in range(1, pool.v.N_CNT + 1):
            if n == count:
                continue
            change = masses[j] * (n - count)
            goal = mass + .5 * change
            if abs(change) <= (.2 + 2e-12) * goal:
                yield j, n, goal


def difference(pool, elements, counts, j, n, goal):
    """Subtract selected two-horizon feature sums, cancelling the common prefix."""
    def selected(k, values, pending):
        return pool.features(elements[:k], values[:k], pending, goal, 2)

    other = counts.copy()
    other[j] = n
    diff = np.zeros((2, 4))
    candidates = selected(j, counts, elements[j])
    diff[1] = candidates[counts[j]-1] - candidates[n-1]
    for k in range(j+1, len(elements)+1):
        stop = k == len(elements)
        token = pool.stop if stop else elements[k]
        for values, sign in ((counts, 1), (other, -1)):
            diff[0] += sign * selected(k, values, None)[pool.index[token]]
            if not stop:
                diff[1] += sign * selected(k, values, token)[values[k]-1]
    return diff


def examples(pool, seqs):
    grammar = GrammarMask(pool.v)
    batches = [[], []]
    contrasts, weights = [], []
    skipped = 0
    for start in range(0, len(seqs), 128):
        batch = seqs[start:start+128]
        tokens = pad_batch(batch, pool.v.index["<EOS>"])
        density = np.array([pool.v.decode_density(s) for s in batch], dtype=float)
        assert np.isfinite(density).all() and (density > 0).all()
        legal = grammar.masks_for(tokens)
        for kind, ids in enumerate(pool.ids):
            i, j, features = map(np.asarray, zip(*pool.rows(tokens[:, :-1], density, kind, 2)))
            target = tokens[i, j+1]
            valid = legal[i, j+1, target]
            mask = legal[i, j+1][:, ids]
            assert np.array_equal(ids[pool.index[target]], target)
            batches[kind].append((mask[valid], features[valid], pool.index[target[valid]]))
        valid = np.take_along_axis(legal, tokens[..., None], axis=2)[:, 1:, 0].all(axis=1)
        for ok, seq in zip(valid, batch):
            if not ok:
                skipped += 1
                continue
            el = np.asarray(seq[10:-2:2])
            counts = pool.count[seq[11:-2:2]]
            changes = list(perturbations(pool, el, counts))
            if not changes:
                continue
            contrasts.extend(difference(pool, el, counts, *change) for change in changes)
            weights.extend([1 / len(changes)] * len(changes))
        if start % 1024 == 0:
            print("MP-20 train", start+len(batch), "pairs", len(contrasts), flush=True)
    anchor = [tuple(map(np.concatenate, zip(*rows))) for rows in batches]
    assert contrasts and np.isfinite(contrasts).all()
    info = dict(eligible=len(seqs), grammar_invalid=skipped, paired=round(sum(weights)),
                comparisons=len(weights), decisions=[len(row[2]) for row in anchor])
    return anchor, np.asarray(contrasts), np.asarray(weights), info


def likelihood(w, mask, features, y):
    scores = np.where(mask, np.einsum("ijk,k->ij", features, w), -np.inf)
    norm = logsumexp(scores, axis=1)
    rows = np.arange(len(y))
    grad = np.exp(scores - norm[:, None])
    grad[rows, y] -= 1
    return (norm - scores[rows, y]).sum() + .5 * (w @ w), np.einsum("ij,ijk->k", grad, features) + w


def objective(w, anchor, contrasts, weights):
    terms, grad = zip(*(likelihood(row, *records) for row, records in zip(w, anchor)))
    margin = np.einsum("ijk,jk->i", contrasts, w)
    rank = weights @ np.logaddexp(0., -margin)
    gradient = np.asarray(grad) - np.einsum("i,ijk->jk", weights * expit(-margin), contrasts)
    return float(sum(terms) + rank), gradient, dict(anchor=list(map(float, terms)), ranking=float(rank))


def initialize(logits,features,targets):
    row = np.arange(len(targets))
    gold = features[row,targets].sum(0)
    def objective(w):
        scores = logits+np.einsum("ijk,k->ij",features,w)
        norm = logsumexp(scores,axis=1)
        p = np.exp(scores-norm[:,None])
        return (norm-scores[row,targets]).sum()+.5*w@w,np.einsum("ij,ijk->k",p,features)-gold+w
    init = np.zeros(len(gold))
    result = minimize(objective,init,jac=True,method="L-BFGS-B",options={"ftol":1e-14,"gtol":1e-7})
    assert result.success and np.max(np.abs(result.jac))<.001 and np.isfinite(result.fun),result
    return result.x


def solve(base, anchor, contrasts, weights):
    def loss(delta):
        value, grad, _ = objective(base + delta.reshape(2, 4), anchor, contrasts, weights)
        return value, grad.ravel()

    result = minimize(loss, np.zeros(8), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-16, "gtol": 1e-7})
    assert result.success and np.max(np.abs(result.jac)) < .001 and np.isfinite(result.fun), result
    return base + result.x.reshape(2,4)


def contrast(pool, elements, counts):
    """Nearest mass substitution without any in-band neutral count."""
    if not pool.z[elements].all() or pool.z[elements] @ counts:
        return None
    prefix = pool.mass[elements[:-1]] @ counts[:-1]
    mass = prefix + pool.mass[elements[-1]] * counts[-1]
    needed = pool.z[elements[-1]] * counts[-1]
    change = prefix + pool.m - mass
    goal = mass + .5 * change
    error = np.abs(change) / (2 * goal)
    neutral = needed / pool.z[pool.el]
    feasible = (neutral == np.floor(neutral)) & (neutral >= 1) & (neutral <= pool.v.N_CNT)
    feasible &= np.abs(prefix + pool.mass[pool.el] * neutral - goal) <= (.1 + 1e-12) * goal
    valid = (error <= .1 + 1e-12) & ~feasible & ~np.isin(pool.el, elements)
    if not valid.any():
        return None
    index = np.argmin(np.where(valid, np.abs(change), np.inf))
    return index, goal[index], max(0., 1 - 10 * error[index])


def terminal_coefficient(x):
    assert x.size and np.all((0 <= x) & (x <= 1)) and x.sum() > 0
    def derivative(w):
        return w - x @ expit(-w*x)
    w = brentq(derivative, 0., x.sum())
    assert abs(derivative(w)) < 1e-7
    return w


def fit_terminal(pool, seqs):
    grammar = GrammarMask(pool.v)
    values = []
    for start in range(0, len(seqs), 128):
        batch = seqs[start:start+128]
        tokens = pad_batch(batch, pool.v.index["<EOS>"])
        mask = grammar.masks_for(tokens)
        valid = np.take_along_axis(mask, tokens[..., None], axis=2)[:, 1:, 0].all(axis=1)
        for ok, seq in zip(valid, batch):
            if not ok:
                continue
            elements = np.asarray(seq[10:-2:2])
            counts = pool.count[seq[11:-2:2]]
            pair = contrast(pool, elements, counts)
            if pair is not None:
                index, goal, score = pair
                f = pool.features(elements[:-1], counts[:-1], None, goal, 1)
                assert f[pool.index[pool.el[index]], 0] == 0
                assert abs(f[pool.index[elements[-1]], 1] - score) < 1e-9
                values.append(score)
    assert len(values) == 6306
    return terminal_coefficient(np.asarray(values))


def matched(pool,e,n,j,options):
    total = pool.mass[e]@n
    candidates,masses = options
    change = masses-pool.mass[e[j]]*n[j]
    allowed = ~np.isin(candidates,e)
    if not allowed.any():
        return None
    i = np.argmin(np.where(allowed,np.abs(change),np.inf))
    goal = total+.5*change[i]
    if abs(change[i])> (.2+2e-12)*goal:
        return None
    return candidates[i],goal


def optimize(x):
    x = np.asarray(x)
    assert x.size and np.isfinite(x).all() and (abs(x)<=1+1e-10).all()
    def grad(w):
        return w-x@expit(-w*x)
    w = 0. if grad(0)>=0 else brentq(grad,0.,1.+abs(x).sum())
    loss = np.logaddexp(0.,-w*x).sum()+.5*w*w
    assert np.isfinite(loss) and loss<=len(x)*np.log(2)+1e-8
    return w


def contrasts(pool, rows):
    assert len(rows)==26910
    seqs = [pool.v.encode(r) for r in rows]
    errors,cases = [],[]
    candidates = np.repeat(sorted(pool.prior),16)
    options = candidates,pool.mass[candidates]*np.tile(np.arange(1,17),len(candidates)//16)
    grammar = GrammarMask(pool.v)
    for start in range(0,len(rows),256):
        subset = seqs[start:start+256]
        batch = pad_batch(subset,pool.v.index["<EOS>"])
        valid = np.take_along_axis(grammar.masks_for(batch),batch[...,None],axis=2)[:,1:,0].all(axis=1)
        for j,(seq,ok) in enumerate(zip(subset,valid,strict=True)):
            decoded = pool.v.decode_density(seq)
            density = rows[start+j].density
            if not decoded or not np.isfinite(decoded):
                continue
            errors.append(abs(np.log(decoded/density)))
            el = np.asarray(seq[10:-2:2])
            n = pool.count[seq[11:-2:2]]
            if not ok or len(el)<2:
                continue
            profile = convolve_charge(el,n,pool.prior)
            if profile is None or not probability(*profile):
                continue
            pair = matched(pool,el,n,len(el)-1,options)
            if pair is None:
                continue
            goal = (pool.mass[el]@n)*density/decoded
            cases.append((el,n,pair[0],pair[1],goal,goal*MASS_UNIT/density))
    width = float(np.median(errors)/ndtri(.75))
    assert np.isfinite(width) and width>0
    return cases,width


def fit(network, rows, records):
    charges = states()
    pool = Completions(network)
    seqs = [pool.v.encode(r) for r in rows if eligible(r.formula,charges)]
    if len(seqs) != 6307:
        raise ValueError("Expected 6,307 charge-balanced training rows")
    anchor, comparisons, weights, info = examples(pool, seqs)
    start = np.array([initialize(np.where(mask,0.,-np.inf),f,y) for mask,f,y in anchor])
    ranked = solve(start,anchor,comparisons,weights)
    ranked[0,1] += fit_terminal(pool,seqs)
    del anchor, comparisons, pool
    raw,adjusted,sigma = reconstruct(rows,records)
    pool = MultipleStates(network)
    cases,width = contrasts(pool,rows)
    if len(cases) != 19012:
        raise ValueError("Unexpected number of neutral last-element pairs")
    differences = []
    for e,n,alternative,midpoint,_,_ in cases:
        f = pool.evidence(e[:-1],n[:-1],midpoint)
        differences.append(f[pool.index[e[-1]]]-f[pool.index[alternative]])
    multi = optimize(differences)
    joint = {}
    for setting,volume in (("precision",None),("unscaled",(raw,sigma)),("calibrated",(adjusted,sigma))):
        head = JointScore(network,width,volume)
        differences = []
        for e,n,alternative,_,goal,v in cases:
            f = head.score(e[:-1],n[:-1],None,goal,v)
            differences.append(f[pool.index[e[-1]]]-f[pool.index[alternative]])
        joint[setting] = optimize(differences)
    return dict(completion=ranked.tolist(),multi=multi,joint=joint,width=width,scatter=sigma,
                unscaled=raw,calibrated=adjusted,training=info)
