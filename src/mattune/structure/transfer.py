"""Retrieve and screen one donor structure for an unedited proposal."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import permutations, product
from math import gcd

from ase.data import atomic_numbers, covalent_radii
from ase.geometry import cellpar_to_cell, minkowski_reduce
import numpy as np
from pymatgen.core import Structure

from mattune.crystal import mp20

TRAIN = "133bab58dba02d316f9f91174839f17802dce648be4e8659d1a42b32b97fa01d"
ROTATIONS = np.stack([a for order in permutations(range(3)) for sign in product((-1,1),repeat=3)
                      if np.linalg.det(a:=np.eye(3)[list(order)]*sign)>0])


def signature(counts):
    return tuple(sorted(counts.values()))


def ratio(counts):
    g = gcd(*counts.values())
    return {e:n//g for e,n in counts.items()}


def species(counts):
    def order(e):
        return counts[e],mp20.ELECTRONEG[e],covalent_radii[atomic_numbers[e]],e
    return sorted(counts,key=order)


def descriptors(order):
    return np.log([[covalent_radii[atomic_numbers[e]],mp20.ELECTRONEG[e]] for e in order])


def repeats(k):
    for i in range(1,k+1):
        if k%i==0:
            for j in range(1,k//i+1):
                if k%(i*j)==0:
                    yield (i,j,k//(i*j))


def training(path):
    if sha256(path.read_bytes()).hexdigest()!=TRAIN:
        raise ValueError("Expected the canonical MP-20 training CSV")
    bank = defaultdict(list)
    retained = 0
    with path.open(newline="") as handle:
        for i,row in enumerate(csv.DictReader(handle)):
            c = mp20.parse_cif(row["cif"])
            if c is None:
                continue
            retained += 1
            if c.formula.keys()<=mp20.ELECTRONEG.keys():
                bank[signature(c.formula)].append((i,c,row["cif"]))
    assert retained==26910 and i+1==27136
    return bank


def nearest(query,bank):
    counts = query["counts"]
    if not counts.keys()<=mp20.ELECTRONEG.keys():
        return None
    target = ROTATIONS@query["cell"]
    order = species(counts)
    dest = descriptors(order)
    weights = [counts[e] for e in order]
    best,choice,eligible = None,None,0
    for k in range(1,gcd(*weights)+1):
        if any(n%k for n in weights):
            continue
        for i,c,cif in bank.get(tuple(n//k for n in weights),[]):
            if ratio(c.formula)==ratio(counts):
                continue
            eligible += 1
            source = species(c.formula)
            chem = np.average(((descriptors(source)-dest)**2).sum(axis=1),weights=weights)
            if best and round(float(chem),12)>best[0]:
                continue
            lattice = cellpar_to_cell((*c.lengths,*c.angles))
            for d in repeats(k):
                stretch = np.linalg.svd(np.linalg.inv(np.diag(d)@lattice)@target,compute_uv=False)
                scores = np.round(chem+np.mean(np.log(stretch)**2,axis=1),12)
                j = int(scores.argmin())
                key = (float(scores[j]),i,d,j)
                if best is None or key<best:
                    best = key
                    choice = (cif,dict(score=key[0],row=i,repeat=list(d),rotation=j,
                                       mapping=dict(zip(source,order,strict=True))))
    if choice:
        choice[1]["eligible_rows"] = eligible
    return choice


def transfer(symbols,frac,choice):
    d = np.array(choice["repeat"])
    rotation = ROTATIONS[choice["rotation"]]
    offsets = np.array(list(product(*(range(int(n)) for n in d))))
    sites = ((np.asarray(frac)+offsets[:,None,:])/d)@rotation
    return dict(symbols=[choice["mapping"][e] for e in symbols]*len(offsets),
                frac=(sites.reshape(-1,3)%1).tolist())


def predict(query,donor,choice):
    def radii(symbols):
        return covalent_radii[[atomic_numbers[e] for e in symbols]]
    symbols = [e.symbol for e in donor.species]
    before = radii(symbols)
    after = radii([choice["mapping"][e] for e in symbols])
    distances = donor.distance_matrix.copy()
    reduced,_ = minkowski_reduce(donor.lattice.matrix)
    np.fill_diagonal(distances,np.linalg.norm(reduced,axis=1).min())
    cutoff = float(distances.min(axis=1).max())+1e-6
    i,j,_,length = donor.get_neighbor_list(cutoff)
    length = np.round(length,10)
    shortest = np.full(len(donor),np.inf)
    np.minimum.at(shortest,i,length)
    assert np.isfinite(shortest).all() and shortest.min()>0
    tied = length==shortest[i]
    i,j = i[tied],j[tied]
    ratio = (after[i]+after[j])/(before[i]+before[j])
    expansion = (np.bincount(i,weights=np.log(ratio))/np.bincount(i)).mean()
    volume = float(donor.volume*np.prod(choice["repeat"])*np.exp(3*expansion))
    assert np.isfinite(volume) and volume>0
    return query["density"]*query["volume"]/volume


def choose(query, bank):
    pick = nearest(query, bank)
    if pick is None:
        return dict(donor=None, prediction=None, accept=False), None
    cif, donor = pick
    structure = Structure.from_str(cif, fmt="cif", primitive=False)
    if not structure.is_ordered:
        raise ValueError("Disordered donor")
    prediction = predict(query, structure, donor)
    accept = .9*query["target"] <= prediction <= 1.1*query["target"]
    decision = dict(donor=donor, prediction=prediction, accept=accept)
    if not accept:
        return decision, None
    placed = transfer([e.symbol for e in structure.species], structure.frac_coords, donor)
    if Counter(placed["symbols"]) != query["counts"]:
        raise ValueError("Donor changed the proposal composition")
    return decision, placed
