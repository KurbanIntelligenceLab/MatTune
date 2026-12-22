from functools import lru_cache


@lru_cache(maxsize=None)
def element(symbol):
    from smact import Element
    return Element(symbol)


def _smact_screens(formula: dict[str, int]) -> tuple[bool, bool]:
    from smact.screening import pauling_test
    try:
        els = [element(e) for e in formula]
    except Exception:
        return False, False
    counts = tuple(int(formula[e]) for e in formula)
    ox_combos = [e.oxidation_states for e in els]
    if any(not o for o in ox_combos):
        return False, False
    import itertools
    balanced = False
    ordered = False
    for states in itertools.product(*ox_combos):
        if sum(s * c for s, c in zip(states, counts, strict=False)) != 0:
            continue
        balanced = True
        try:
            electronegs = [e.pauling_eneg for e in els]
            if None in electronegs:
                continue
            if pauling_test(states, electronegs):
                ordered = True
                break
        except Exception:
            continue
    return balanced, ordered
