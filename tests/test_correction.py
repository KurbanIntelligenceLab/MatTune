from collections import Counter
import gzip
import json
from pathlib import Path

from mattune.crystal.correction import assess, choose, correct, replay, MASS_UNIT
from mattune.crystal.mp20 import ATOMIC_MASS


def test_beyond_training_cell_size():
    path = Path(__file__).resolve().parents[1] / "results/external_comparison/mattune/s0-t1.625.json.gz"
    with gzip.open(path) as stream:
        row = json.load(stream)["rows"][182]
    assert row["formula_counts"] == {"O":12, "S":12}
    result = correct(row, 1.625)
    assert result["formula_counts"] == {"O":11, "S":11}
    assert result["volume_angstrom3"] == row["volume_angstrom3"]
    assert "tokens" not in result
    assert correct(result, 1.625) is result


def test_edited_count_outside_vocabulary():
    volume = 600
    target = MASS_UNIT * (9 * ATOMIC_MASS["Mg"] + 18 * ATOMIC_MASS["Cl"]) / volume
    # An edit can cross the vocabulary boundary when chemical balance requires it.
    raw = assess({"Mg":9, "Cl":16}, volume, target)
    chosen = choose(raw, raw, target, 1, Counter())
    assert chosen["counts"] == {"Mg":9, "Cl":18}
    assert chosen["passed"]


def test_repeats_and_failures_stay_in_batch():
    hit = assess({"Na":1, "Cl":1}, 45, 2.2)
    assert hit["passed"]
    batch = [hit, hit] + [None]*62
    info, stages = replay(batch, 2.2)
    assert stages == [batch]*3
    for summary in info["scores"].values():
        assert summary["decoded"] == summary["passed"] == 2
        assert summary["distinct"] == 1 and summary["empty16"] == 3
    assert sum(c["alternatives"] for c in info["cost"].values()) == 0
