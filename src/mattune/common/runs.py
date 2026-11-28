"""Explicit fresh output directories for experiment runners."""
import argparse
import os
from pathlib import Path
import sys
from mattune.common.paths import RESULTS

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--output-dir", type=Path)
_options, _remaining = _parser.parse_known_args()
if _options.output_dir is not None:
    sys.argv[1:] = _remaining
_DESTINATION = _options.output_dir or (Path(os.environ["MATTUNE_OUTPUT_DIR"]) if "MATTUNE_OUTPUT_DIR" in os.environ else None)


def output_directory(category):
    return _DESTINATION.resolve() if _DESTINATION else RESULTS / category


def prepare_output(path):
    if _DESTINATION is None:
        raise ValueError("Supply --output-dir PATH (a new directory outside released results).")
    path = Path(path).resolve()
    if path == RESULTS or path.is_relative_to(RESULTS):
        raise ValueError("Experiment outputs cannot overwrite released results.")
    path.mkdir(parents=True, exist_ok=False)
