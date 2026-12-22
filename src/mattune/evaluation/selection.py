"""Replay the training-only calibration audit and the development selection rule."""
import gzip
import json
from math import isclose
from statistics import mean

from mattune.crystal.correction import assess, common_balance, replay
from mattune.evaluation.validation import summarize_batches


def summarize(proposals, target):
    if len(proposals) != 256:
        raise ValueError("Expected four complete batches")
    rows = [assess(*x, target) if x else None for x in proposals]
    strict = sum(bool(r and all(r["screens"]) and common_balance(r["key"])) for r in rows)
    scores = [replay(rows[i:i+64], target)[0]["scores"] for i in range(0, 256, 64)]
    raw = [s["raw"] for s in scores]
    stats = summarize_batches(raw)
    return dict(strict_fraction=strict/256, band_fraction=stats["band_fraction"],
                single_mae=stats["single_mae"], best16=stats["best16"],
                common_per64=stats["common_per64"],
                paired_common_per64=mean(b["paired"]["common"] for b in scores))


def aggregate(records, protocol):
    cells = {(r["seed"], r["target"]): summarize(r["rows"], r["target"]) for r in records}
    targets = protocol["targets"]
    expected = {(s, t) for s in protocol["seeds"] for t in targets}
    if set(cells) != expected or len(records) != len(expected):
        raise ValueError("Missing or duplicate selection records")
    def group(requests):
        return [{k:mean(cells[s,t][k] for t in requests) for k in cells[s,requests[0]]}
                for s in protocol["seeds"]]
    return {"low":group(targets[:4]), "all":group(targets)}


def select(summaries):
    control = summaries["control"]
    for setting in ("calibrated", "unscaled", "precision"):
        arm = summaries[setting]
        if not all(arm["low"][0][k] > control["low"][0][k] for k in ("strict_fraction", "common_per64")):
            continue
        if arm["all"][0]["band_fraction"] < control["all"][0]["band_fraction"]:
            continue
        def delta(group, key):
            return mean(x[key] for x in arm[group]) - mean(x[key] for x in control[group])
        if all(delta("low", k) > 0 for k in ("strict_fraction", "common_per64")) and all(
            delta(g,"single_mae") <= 0 and delta(g,"best16") <= 0 and
            delta(g,"band_fraction") >= 0 and delta(g,"paired_common_per64") >= 0
            for g in ("low", "all")
        ):
            return setting
    return None


def verify(results):
    folder = results / "density_control"
    data = json.loads((folder / "selection.json").read_text())
    labels = json.loads((folder / "calibration.json").read_text())
    if [x["rank"] for x in labels] != list(range(96)):
        raise ValueError("Expected 96 distinct ranked records")
    valid = sum(x["completed"] and x["converged"] and x["geometry"] for x in labels[:72])
    if valid != 70 or any(x["split"] != "calibration" for x in labels[:72]):
        raise ValueError("Incorrect calibration split")
    summaries = {}
    for setting in data["protocol"]["settings"]:
        with gzip.open(folder / f"{setting}.json.gz") as handle:
            summaries[setting] = aggregate(json.load(handle), data["protocol"])
        for group, items in summaries[setting].items():
            for obs, ref in zip(items, data["summaries"][setting][group], strict=True):
                for key, value in obs.items():
                    if not isclose(value, ref[key], abs_tol=1e-12):
                        raise ValueError((setting, group, key, value, ref[key]))
    choice = select(summaries)
    if choice != data["selected"] or choice != "calibrated":
        raise ValueError("Selection does not recover calibrated volume")
    return dict(selection=choice, calibration_converged=valid, development_attempts=30720)
