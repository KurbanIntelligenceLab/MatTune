"""Decode and screen one proposal at a time, including failed draws."""
import math
from mattune.crystal.correction import chemistry, WINDOW
from mattune.crystal.mp20 import ATOMIC_MASS


def is_structurally_valid(toks: list[str]) -> bool:
    """One well-formed composition and cell, with a count for every element named."""
    return (toks.count("<COMP>") == 1 and toks.count("<END_COMP>") == 1
            and toks.count("<CELL>") == 1 and toks.count("<END_CELL>") == 1
            and sum(t.startswith("len:") for t in toks) == 3
            and sum(t.startswith("ang:") for t in toks) == 3
            and sum(t.startswith("el:") for t in toks)
            == sum(t.startswith("cnt:") for t in toks)
            and sum(t.startswith("el:") for t in toks) >= 1)


def sequences_to_items(seqs, V):
    items = []
    n_parsed = 0
    for s in seqs:
        toks = [V.tokens[i] for i in s]
        ok = is_structurally_valid(toks)
        if not ok:
            continue
        n_parsed += 1
        formula, cur_el, lens, angs = {}, None, [], []
        for tok in toks:
            if tok.startswith("el:"):
                cur_el = tok[3:]
            elif tok.startswith("cnt:") and cur_el:
                formula[cur_el] = formula.get(cur_el, 0) + int(tok[4:])
                cur_el = None
            elif tok.startswith("len:"):
                j = int(tok[4:])
                lens.append(V.LEN_LO + (j + 0.5) * (V.LEN_HI - V.LEN_LO) / V.N_LEN)
            elif tok.startswith("ang:"):
                j = int(tok[4:])
                angs.append(V.ANG_LO + (j + 0.5) * (V.ANG_HI - V.ANG_LO) / V.N_ANG)
        vol = V.cell_volume(lens, angs) if len(lens) == 3 and len(angs) == 3 else None
        n_atoms = sum(formula.values())
        if not formula or vol is None or n_atoms == 0:
            continue
        if any(e not in ATOMIC_MASS for e in formula):
            continue
        items.append((formula, vol, n_atoms))
    return items, n_parsed


def assess(sequence, vocab, window=WINDOW):
    # One row per attempt, including sequences that the existing decoder rejects.
    items, _ = sequences_to_items([sequence], vocab)
    density = vocab.decode_density(sequence)
    row = {"tokens": sequence, "decoded": False}
    if not items or density is None or not math.isfinite(density) or not 0 < density < 100:
        return row
    formula, volume, n_atoms = items[0]
    divisor = math.gcd(*formula.values())
    reduced = tuple(sorted((element, count // divisor) for element, count in formula.items()))
    balanced, ordered = chemistry(reduced)
    return {**row, "decoded": True, "density_g_cm3": float(density),
            "formula_counts": formula, "reduced_formula": "".join(
                el + (str(n) if n > 1 else "") for el, n in reduced),
            "volume_angstrom3": float(volume), "charge_balanced": bool(balanced),
            "electronegativity_ordered": bool(ordered),
            "packing_pass": bool(window["lo_1pct"] <= volume / n_atoms <= window["hi_99pct"])}
