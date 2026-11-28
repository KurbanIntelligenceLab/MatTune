import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize("command", [None, "train", "generate", "correct", "verify"])
def test_installed_commands_outside_checkout(command, tmp_path):
    args = [sys.executable, "-m", "mattune"] + ([command] if command else []) + ["--help"]
    result = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_experiment_requires_fresh_output(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = root / "experiments/finite_sequence/compute_ground_truth.py"
    result = subprocess.run([sys.executable, str(script)], cwd=root, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Supply --output-dir" in result.stderr
    result = subprocess.run([sys.executable, str(script), "--output-dir", str(root / "results")], cwd=root, capture_output=True, text=True)
    assert result.returncode != 0
    assert "cannot overwrite released results" in result.stderr
