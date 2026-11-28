"""Locations for repository experiment runners; weights remain local."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("MATTUNE_ROOT", os.environ.get("CPT_ROOT", Path.cwd()))).resolve()
REVISION_RESULTS = Path(os.environ.get("MATTUNE_REVISION_RESULTS", ROOT / "results/revision"))
CHECKPOINTS = Path(os.environ.get("MATTUNE_CHECKPOINT_DIR", ROOT / "development/checkpoints"))
