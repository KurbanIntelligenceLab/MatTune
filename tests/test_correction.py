import importlib.util
from pathlib import Path


def test_saved_point_and_ceiling_edits_across_three_seeds():
    path = Path(__file__).resolve().parents[1] / "experiments/count_correction/verify.py"
    spec = importlib.util.spec_from_file_location("correction_replay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
