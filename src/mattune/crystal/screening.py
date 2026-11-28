"""Composition/cell assessment and shortlist metrics shared by MatTune workflows."""
import math
import statistics
from functools import lru_cache
from mattune.crystal.generated_plausibility import sequences_to_items
from mattune.crystal.plausibility_screen import _smact_screens

@lru_cache(maxsize=32768)
def chemistry(reduced_formula):
    return _smact_screens(dict(reduced_formula))


def assess(sequence, vocab, window):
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


def summarize(rows, target, rule):
    hits = []
    for row in rows:
        in_spec = False
        if row["decoded"] and row["charge_balanced"] and row["electronegativity_ordered"] and row["packing_pass"]:
            density = row["density_g_cm3"]
            in_spec = density <= target if rule == "mass_ceiling" else 0.9 * target <= density <= 1.1 * target
        hits.append(row["reduced_formula"] if in_spec else None)

    # Keep the first qualifying example of each formula, in generation order.
    first = {}
    for index, formula in enumerate(hits):
        if formula is not None:
            first.setdefault(formula, index + 1)
    fill_at_budget = {}
    for budget in (16, 64, 256):
        counts = [len(set(hits[i:i + budget]) - {None})
                  for i in range(0, len(rows) - budget + 1, budget)]
        if counts:
            fill_at_budget[str(budget)] = {"groups": len(counts),
                                           "fraction_with_five": sum(n >= 5 for n in counts) / len(counts)}
    thousands = [len(set(hits[i:i + 1000]) - {None})
                 for i in range(0, len(rows) - 999, 1000)]
    limit = min(5, len(first))
    ids = list(first.values())[:limit]
    return {"attempts": len(rows), "qualifying_attempts": sum(f is not None for f in hits),
            "unique_reduced_formulas": len(first),
            "unique_element_sets": len({tuple(sorted(rows[i - 1]["formula_counts"])) for i in first.values()}),
            "first_five_attempt_ids": ids,
            "attempts_to_fifth": ids[-1] if limit == 5 else None, "fill_by_budget": fill_at_budget,
            "distinct_hits_by_complete_block_of_1000": thousands,
            "mean_distinct_hits_per_1000": statistics.mean(thousands) if thousands else None}
