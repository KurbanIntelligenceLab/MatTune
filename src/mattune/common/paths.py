"""Repository input paths; experiment outputs must be specified separately."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("MATTUNE_ROOT", Path.cwd())).resolve()
RESULTS = Path(os.environ.get("MATTUNE_RESULTS_DIR", ROOT / "results")).resolve()
CHECKPOINTS = Path(os.environ.get("MATTUNE_CHECKPOINT_DIR", ROOT / "development/checkpoints")).resolve()
