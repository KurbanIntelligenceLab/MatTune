import json
from pathlib import Path
import sys

import pytest

from mattune.cli import main
from mattune.evaluation.selection import select, verify
from mattune.evaluation.verify import check_inventory


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_all_evidence_indexed():
    assert check_inventory(RESULTS) > 0
    for entry in json.loads((RESULTS / "index.json").read_text()).values():
        for key in ("runner", "configuration"):
            assert (ROOT / entry[key]).is_file()


def test_incomplete_archive_rejected(tmp_path):
    (tmp_path / "manifest.json").write_text('{"sha256":{"scores.json":"absent"}}')
    with pytest.raises(ValueError, match="scores.json"):
        check_inventory(tmp_path)


def test_selection_replay():
    assert verify(RESULTS)["selection"] == "calibrated"
    records = json.loads((RESULTS / "density_control/selection.json").read_text())["summaries"]
    for choice in ("calibrated","unscaled","precision"):
        assert select(records) == choice
        records[choice]["low"][0]["common_per64"] = 0
    assert select(records) is None


def test_cli_preserves_raw_proposals(tmp_path, monkeypatch):
    path = RESULTS / "external_comparison/mattune/s0-t1.625.json.gz"
    output = tmp_path / "corrected.json"
    args = ["mattune","correct","--input",str(path),"--target","1.625","--output",str(output)]
    monkeypatch.setattr(sys,"argv",args.copy())
    main()
    data = json.loads(output.read_text())
    assert len(data["raw_rows"]) == len(data["rows"]) == 256
    assert data["raw_rows"][182]["formula_counts"] != data["rows"][182]["formula_counts"]
    monkeypatch.setattr(sys,"argv",args.copy())
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
