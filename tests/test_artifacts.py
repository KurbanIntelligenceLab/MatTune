import json
from pathlib import Path
import pytest
from mattune.evaluation.integrity import verify_manifest
from mattune.common.artifacts import emit


def test_released_inventory_and_index():
    root = Path(__file__).resolve().parents[1]
    manifest = verify_manifest(root / "results")
    index = json.loads((root / "results/index.json").read_text())
    indexed = [p for item in index["experiments"].values() for p in item["results"]]
    assert sorted(indexed) == sorted(e["file"] for e in manifest["records"])
    assert all((root / item["configuration"]).is_file() for item in index["experiments"].values())


def test_artifact_writer_refuses_overwrite(tmp_path):
    emit("sample", {"value": 1}, config={}, seeds=[], script="test", results_dir=tmp_path)
    before = (tmp_path / "sample.json").read_bytes()
    with pytest.raises(FileExistsError):
        emit("sample", {"value": 2}, config={}, seeds=[], script="test", results_dir=tmp_path)
    assert (tmp_path / "sample.json").read_bytes() == before
