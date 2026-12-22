from pathlib import Path
import subprocess
import sys


def test_development_comparisons():
    report = subprocess.check_output(
        [sys.executable, "-m", "experiments.density_control.development"],
        cwd=Path(__file__).resolve().parents[1], text=True,
    )
    ablation, comparison = report.strip().split("\n\n")
    assert ablation.splitlines()[1:] == [
        "Density only (matched) | 43.01 ± 0.43 | 17.99 ± 1.33",
        "Remaining mass | 84.95 ± 2.80 | 12.54 ± 0.44",
        "MatTune (revised) | 88.54 ± 1.34 | 40.31 ± 0.10",
    ]
    assert len(comparison.splitlines()) == 10
    assert "MatTune (original) | None | 42.02 ± 0.39" in comparison
    assert "MatTune (revised) | Paired | 92.76 ± 1.04 | 39.43 ± 0.51" in comparison
    assert "CrystaLLM-π | Paired | 81.16 ± 0.52 | 27.68 ± 0.36" in comparison
