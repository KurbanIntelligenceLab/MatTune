"""Read auditable JSON experiment configurations."""
import json
from mattune.common.paths import ROOT


def experiment_config(name):
    return json.loads((ROOT / "configs" / f"{name}.json").read_text())
