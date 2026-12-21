from collections import Counter
import gzip
import json
from pathlib import Path

import pytest

from mattune.evaluation.validation import MAT, PI, compare, parse_sites, summarize_batches, verify

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_joint_replay():
    report = verify(RESULTS)
    assert report["attempts_per_generator"] == {MAT: 7680, PI: 7680}
    assert report["workload"][MAT]["alternatives"] == 99055
    assert report["workload"][PI]["alternatives"] == 190716
    assert report["primary"]["difference"] == pytest.approx((1940 - 1569) / 3072)
    assert report["primary"]["lower"] == pytest.approx(0.09895833333333326)
    assert report["primary"]["upper"] == pytest.approx(0.142578125)
    assert len(report["checks"]) == 9 and all(report["checks"].values())


def test_mislabelled_replicate(tmp_path):
    cfg = json.loads((ROOT / "configs/external_comparison.json").read_text())
    path = Path("mattune/s0-t1.625.json.gz")
    with gzip.open(RESULTS / "external_comparison" / path) as f:
        data = json.load(f)
    data["meta"]["seed"] = 1
    (tmp_path / path.parent).mkdir()
    with gzip.open(tmp_path / path, "wt") as f:
        json.dump(data, f)
    with pytest.raises(ValueError, match="metadata mismatch"):
        compare(tmp_path, cfg)


def test_invalid_sites_remain_failures():
    failures = Counter()
    for r in ({"error": "ValueError"}, {"counts": {"O": 0.5}, "volume": 85},
              {"counts": {"Xx": 2}, "volume": 85}, {"counts": {"O": 2}, "volume": 0}):
        assert parse_sites(r, 2.25, failures) is None
    assert failures == {"parse": 1, "occupancy": 1, "element": 1, "density": 1}


def test_batches_weight_decodes_and_distinct_formulas_separately():
    a = dict(decoded=64, in_band=48, passed=40, distinct=15, common=8, empty16=0, single_mae=1, best16=.1)
    b = dict(decoded=32, in_band=22, passed=20, distinct=10, common=4, empty16=2, single_mae=4, best16=.4)
    result = summarize_batches([a, b, b, a])
    assert result["single_mae"] == 2
    assert result["best16"] == pytest.approx(.2)
    assert result["distinct_per64"] == 12.5
    assert result["duplicates"] == 70
    assert result["failed"] == 64
    assert result["band_fraction"] == 140 / 256
