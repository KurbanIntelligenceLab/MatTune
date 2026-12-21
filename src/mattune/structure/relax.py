"""Maximin initialization and zero-pressure CHGNet relaxation."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np


def place(counts,cell,seed):
    from ase.data import covalent_radii,atomic_numbers
    from pymatgen.core import Lattice
    lattice = Lattice(cell)
    symbols = [e for e in counts for _ in range(counts[e])]
    symbols.sort(key=lambda e:(-covalent_radii[atomic_numbers[e]],e))
    radii = covalent_radii[[atomic_numbers[e] for e in symbols]]
    rng = np.random.Generator(np.random.PCG64(seed))
    sites = [[0.,0.,0.]]
    for j in range(1,len(symbols)):
        options = rng.random((512,3))
        distances = lattice.get_all_distances(options,sites)
        score = (distances/(radii[:j]+radii[j])).min(axis=1)
        sites.append(options[score.argmax()].tolist())
    return dict(symbols=symbols,frac=sites)


def minimum_distance(atoms):
    from ase.geometry import minkowski_reduce
    reduced,_ = minkowski_reduce(atoms.cell)
    pair = atoms.get_all_distances(mic=True)
    np.fill_diagonal(pair,np.inf)
    return float(min(np.linalg.norm(reduced,axis=1).min(),pair.min()))


def snapshot(atoms):
    return dict(cell=atoms.cell.array.tolist(),frac=atoms.get_scaled_positions().tolist(),
                volume=float(atoms.get_volume()),shortest=minimum_distance(atoms),
                energy_per_atom=float(atoms.get_potential_energy()/len(atoms)))


def relax_slot(r,calculator):
    from ase import Atoms
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    data = dict(arm=r["arm"],target=r["target"],seed=r["seed"],selected="index" in r,placed=False,
                completed=False,converged=False,geometry=False,in_band=False,retained=False)
    if "index" not in r:
        return dict(data,failure="empty shortlist")
    if not r["symbols"]:
        return dict(data,failure="disordered sites")
    atoms = Atoms(symbols=r["symbols"],cell=r["cell"],scaled_positions=r["frac"],pbc=True)
    if minimum_distance(atoms)<.5:
        return dict(data,failure="initial contact")
    data["placed"] = True
    atoms.calc = calculator
    try:
        data["initial"] = snapshot(atoms)
        filt = FrechetCellFilter(atoms)
        solver = BFGS(filt,logfile=None)
        solver.run(fmax=.05,steps=200)
        end = snapshot(atoms)
        end["density"] = r["density"]*r["volume"]/end["volume"]
        end["max_force"] = float(np.linalg.norm(atoms.get_forces(),axis=1).max())
        end["max_generalized_force"] = float(np.linalg.norm(filt.get_forces(),axis=1).max())
        end["stress_eV_per_A3"] = atoms.get_stress().tolist()
        json.dumps(end,allow_nan=False)
    except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return dict(data,failure=type(exc).__name__+": "+str(exc)[:180])
    data.update(completed=True,steps=solver.nsteps,final=end,converged=end["max_generalized_force"]<.05,
                geometry=end["shortest"]>=.5,in_band=.9*r["target"]<=end["density"]<=1.1*r["target"],
                energy_change_per_atom=end["energy_per_atom"]-data["initial"]["energy_per_atom"])
    data["retained"] = data["converged"] and data["geometry"] and data["in_band"]
    return data


def calculator():
    import chgnet
    from chgnet.model.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator
    import torch
    weights = Path(chgnet.__file__).parent/"pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
    if version("chgnet") != "0.4.2" or version("ase") != "3.29.0":
        raise RuntimeError("Use chgnet 0.4.2 and ASE 3.29.0 for relaxation.")
    if sha256(weights.read_bytes()).hexdigest() != "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1":
        raise ValueError("CHGNet 0.3.0 checkpoint mismatch")
    torch.set_num_threads(2)
    model = CHGNet.load(model_name="0.3.0",use_device="cpu").eval()
    state = sha256()
    for name,tensor in sorted(model.state_dict().items()):
        state.update(name.encode())
        state.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if state.hexdigest() != "818dbd975187b2df03eb56d0c4f28fdd3bd05aa97758b2c530be80b72cfdc335":
        raise ValueError("Unexpected CHGNet state")
    return CHGNetCalculator(model=model,use_device="cpu",on_isolated_atoms="error")
