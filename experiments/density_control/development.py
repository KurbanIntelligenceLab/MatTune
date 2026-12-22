"""Verify the matched ablation and the generator comparison on development requests."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import gzip
import json
from pathlib import Path

from mattune.evaluation.validation import STAGES, check_equal, score_request, summarize
from mattune.evaluation.verify import check_inventory

LABELS = {"matched": "Density only (matched)", "mass": "Remaining mass",
          "original": "MatTune (original)", "calibrated": "MatTune (revised)", "pi": "CrystaLLM-π"}


def replay(path, protocol):
    with gzip.open(path) as handle:
        records = json.load(handle)
    targets = protocol["targets"]
    expected = {(s, t) for s in protocol["seeds"] for t in targets}
    if len(records) != 30 or {(r["seed"], r["target"]) for r in records} != expected:
        raise ValueError(f"Missing or duplicate development records in {path}")
    cells = {str(s): {} for s in protocol["seeds"]}
    cost = {"single": Counter(), "paired": Counter()}
    for record in records:
        target = record["target"]
        rows = [{"counts": r[0], "volume": r[1]} if r else {} for r in record["rows"]]
        cells[str(record["seed"])][f"{target:g}"] = score_request({"rows": rows}, target, cost, None)
    return summarize(cells, targets)


def verify(results):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    check_inventory(results)
    folder = results / "development_comparison"
    selection = results / "density_control"
    protocol = json.loads((selection / "selection.json").read_text())["protocol"]
    reference = json.loads((folder / "summary.json").read_text())["summaries"]
    scores = {}
    for arm in LABELS:
        source = selection if arm == "calibrated" else folder
        scores[arm] = replay(source / f"{arm}.json.gz", protocol)
        check_equal({k: scores[arm][k] for k in ("mean", "sd", "per_seed")}, reference[arm], arm)
    return scores


def display(scores, stage, fields):
    def value(stat, key):
        number = Decimal(str(scores[stat][stage][key]))
        if key.endswith("_fraction"):
            number *= 100
        places = "0.0001" if key in ("single_mae", "best16") else "0.01"
        return number.quantize(Decimal(places), rounding=ROUND_HALF_UP)
    return [f"{value('mean', k)} ± {value('sd', k)}" for k in fields]


if __name__ == "__main__":
    scores = verify(Path("results"))
    print("Unedited generator | Hits (%) | Strict chemistry (%)")
    for arm in ("matched", "mass", "calibrated"):
        print(LABELS[arm], *display(scores[arm], "raw", ("band_fraction", "strict_fraction")), sep=" | ")
    print("\nGenerator | Search | Hits (%) | Yield/64 | Strict/64 | MAE | Best of 16")
    fields = ("band_fraction", "distinct_per64", "common_per64", "single_mae", "best16")
    for stage in STAGES:
        for arm in ("original", "calibrated", "pi"):
            search = "None" if stage == "raw" else stage.title()
            print(LABELS[arm], search, *display(scores[arm], stage, fields), sep=" | ")
