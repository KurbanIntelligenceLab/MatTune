"""Replay density, chemistry, shortlist yield and search workload on the ten validation requests."""
from collections import Counter
import gzip
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from mattune.crystal import correction, screening
from mattune.crystal.correction import STAGES
from mattune.crystal.mp20 import ATOMIC_MASS, CrystalVocab, ELEMENTS

MAT, PI = "MatTune", "CrystaLLM-π"
FIELDS = ("band_fraction", "single_mae", "best16", "distinct_per64", "common_per64")
TOTALS = ("attempts", "failed", "empty16", "in_band", "passed", "distinct", "common", "duplicates")


def check_equal(actual, expected, path):
    """Allow only floating-point roundoff in reconstructed summaries."""
    if isinstance(expected, dict) and isinstance(actual, dict) and actual.keys() == expected.keys():
        for key in expected:
            check_equal(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, float) and isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
        return
    elif actual != expected:
        raise ValueError(f"Validation mismatch at {path}")


def parse_sites(row, target, failures):
    """Preserve failed parses, unsupported elements and invalid occupancies in the denominator."""
    if "counts" not in row:
        failures["parse"] += 1
        return None
    counts, volume = row["counts"], row["volume"]
    if any(e not in ATOMIC_MASS or e not in correction.COMMON for e in counts):
        failures["element"] += 1
        return None
    if any(n <= 0 or int(n) != n for n in counts.values()):
        failures["occupancy"] += 1
        return None
    mass = sum(ATOMIC_MASS[e] * n for e, n in counts.items())
    if not isfinite(volume) or volume <= 0 or not 0 < correction.MASS_UNIT * mass / volume < 100:
        failures["density"] += 1
        return None
    return correction.assess({e: int(n) for e, n in counts.items()}, volume, target)


def summarize_batches(batches):
    counts = {k: sum(row[k] for row in batches)
              for k in ("decoded", "in_band", "passed", "distinct", "common", "empty16")}
    n = len(batches)
    decoded, groups = counts["decoded"], n * 4 - counts["empty16"]
    if not decoded:
        raise ValueError("No decoded proposals for this request and replicate")
    single = sum(r["single_mae"] * r["decoded"] for r in batches if r["decoded"])
    best = sum(r["best16"] * (4 - r["empty16"]) for r in batches if r["best16"] is not None)
    return dict(attempts=n * 64, failed=n * 64 - decoded, duplicates=counts["passed"] - counts["distinct"],
                distinct_per64=counts["distinct"] / n, common_per64=counts["common"] / n,
                band_fraction=counts["in_band"] / (n * 64), single_mae=single / decoded,
                best16=best / groups, **counts)


def score_request(data, target, cost, vocab):
    failures = Counter()
    if vocab is None:
        rows = [parse_sites(r, target, failures) for r in data["rows"]]
    else:
        rows = []
        for i, r in enumerate(data["rows"]):
            decoded = screening.assess(r["tokens"], vocab)
            check_equal(decoded, r, f"decoded row {i}")
            rows.append(correction.assess(r["formula_counts"], r["volume_angstrom3"], target) if r["decoded"] else None)
        failures["decode"] = rows.count(None)
    if len(rows) != 256:
        raise ValueError("Expected four consecutive batches of 64 attempts")
    batches = {stage: [] for stage in STAGES}
    chemistry = {stage: Counter() for stage in STAGES}
    strict = []
    for start in range(0, 256, 64):
        info, stages = correction.replay(rows[start:start + 64], target)
        for stage, usage in info["cost"].items():
            cost[stage].update(usage)
        for stage, items in zip(STAGES, stages, strict=True):
            batches[stage].append(info["scores"][stage])
            decoded = [item for item in items if item is not None]
            passes = [item["key"] for item in decoded if all(item["screens"])]
            common = sum(map(correction.common_balance, passes))
            chemistry[stage].update(attempts=64, decoded=len(decoded), packed=len(passes), common=common)
            if stage == "raw":
                strict.append(common)
    scores = {stage: summarize_batches(batches[stage]) for stage in STAGES}
    return dict(scores=scores, chemistry=chemistry, blocks=strict, failures=failures)


def average(cells):
    rows = {}
    for stage in STAGES:
        rows[stage] = {k: mean(r["scores"][stage][k] for r in cells) for k in FIELDS}
        rows[stage]["strict_fraction"] = mean(r["chemistry"][stage]["common"] / 256 for r in cells)
    return rows


def summarize(records, targets):
    keys = [f"{t:g}" for t in targets]
    cells = [row[k] for row in records.values() for k in keys]
    per_seed = {s: average([row[k] for k in keys]) for s, row in records.items()}
    per_target = {k: average([row[k] for row in records.values()]) for k in keys}

    def aggregate(fn):
        return {stage: {k: fn(row[stage][k] for row in per_seed.values()) for k in (*FIELDS, "strict_fraction")}
                for stage in STAGES}

    total = {stage: {k: sum(r["scores"][stage][k] for r in cells) for k in TOTALS} for stage in STAGES}
    chemistry = {stage: sum((r["chemistry"][stage] for r in cells), Counter()) for stage in STAGES}
    return dict(mean=aggregate(mean), sd=aggregate(stdev), per_seed=per_seed, per_target=per_target,
                total=total, chemistry=chemistry)


def interval(full, targets, cfg):
    """Resample batches independently within each model, replicate and request."""
    rng = np.random.default_rng(cfg["bootstrap"])

    def sample(arm):
        rows = full[arm]["records"]
        counts = np.array([rows[str(s)][f"{t:g}"]["blocks"] for s in cfg["seeds"] for t in targets])
        idx = rng.integers(4, size=(cfg["resamples"], *counts.shape))
        return counts.mean() / 64, np.take_along_axis(counts[None], idx, axis=2).mean(axis=(1, 2)) / 64

    x, u = sample(MAT)
    y, v = sample(PI)
    lo, hi = np.quantile(u - v, [.025, .975])
    return dict(difference=float(x - y), lower=float(lo), upper=float(hi))


def compare(folder, cfg, provenance=None):
    """Score both generators from raw rows in replicate and request order."""
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled for replay")
    if (cfg["seeds"] != [0, 1, 2] or len(set(cfg["targets"])) != 10 or cfg["low"] != cfg["targets"][:4]
            or cfg["blocks"] != 4 or cfg["batch"] != 64):
        raise ValueError("Unexpected validation grid")
    full, workload = {}, {}
    for arm, subdir in ((MAT, "mattune"), (PI, "pi")):
        vocab = CrystalVocab(ELEMENTS) if arm == MAT else None
        cost = {"single": Counter(), "paired": Counter()}
        records = {}
        checkpoints = {}
        for seed in cfg["seeds"]:
            records[str(seed)] = {}
            for j, t in enumerate(cfg["targets"]):
                path = folder / subdir / f"s{seed}-t{t:g}.json.gz"
                with gzip.open(path) as f:
                    data = json.load(f)
                meta = data["meta"]
                expected = dict(arm=arm, seed=seed, target=t, precision="float32", threads=cfg[subdir + "_threads"])
                if provenance:
                    expected["git_commit"] = provenance["git_commit"]
                if arm == PI:
                    expected.update(sampling_seeds=[cfg["pi_base"] + seed * 100 + j * 10 + b for b in range(4)],
                                    condition=[round(t / 25.494, 4), 0.0],
                                    checkpoint_sha256=cfg["pi"]["sha256"]["model.safetensors"])
                    if len(data["cifs"]) != 256:
                        raise ValueError(f"Missing raw CIFs in {path}")
                else:
                    expected["stream"] = cfg["stream"]
                    expected["checkpoint_sha256"] = checkpoints.setdefault(seed, meta["checkpoint_sha256"])
                    if provenance:
                        expected["checkpoint_sha256"] = provenance["checkpoints_sha256"][seed]
                if any(meta[k] != v for k, v in expected.items()):
                    raise ValueError(f"Sampling metadata mismatch in {path}")
                records[str(seed)][f"{t:g}"] = score_request(data, t, cost, vocab)
        if arm == MAT and len(set(checkpoints.values())) != len(cfg["seeds"]):
            raise ValueError("Expected independent MatTune checkpoints for each replicate")
        workload[arm] = dict(**cost, total=cost["single"] + cost["paired"])
        full[arm] = dict(records=records, low=summarize(records, cfg["low"]), all=summarize(records, cfg["targets"]))
    primary = interval(full, cfg["low"], cfg)
    checks = {"primary": primary["lower"] > 0}
    for group in ("low", "all"):
        x, y = full[MAT][group]["mean"], full[PI][group]["mean"]
        checks[group + "_hits"] = x["raw"]["band_fraction"] > y["raw"]["band_fraction"]
        checks[group + "_mae"] = x["raw"]["single_mae"] < y["raw"]["single_mae"]
        for stage in ("raw", "paired"):
            checks[group + "_" + stage] = x[stage]["common_per64"] > y[stage]["common_per64"]
    return dict(full=full, primary=primary, overall=interval(full, cfg["targets"], cfg),
                checks=checks, success=all(checks.values())), workload


def verify(results):
    folder = Path(results) / "external_comparison"
    reference = folder / "comparison.json"
    expected = json.loads(reference.read_text())
    cfg, origin = expected.pop("protocol"), expected.pop("provenance")
    config = folder.parents[1] / "configs/external_comparison.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Validation configuration differs from the saved protocol")
    costs = json.loads((folder.parent / "count_correction/workload.json").read_text())
    if hashlib.sha256(reference.read_bytes()).hexdigest() != costs["source_sha256"]:
        raise ValueError("Search workload refers to a different comparison")
    actual, workload = compare(folder, cfg, origin)
    check_equal(actual, expected, "comparison")
    check_equal(workload, costs["counts"], "workload")
    return dict(attempts_per_generator={arm: row["all"]["total"]["raw"]["attempts"]
                                        for arm, row in actual["full"].items()},
                primary=actual["primary"], checks=actual["checks"],
                workload={arm: row["total"] for arm, row in workload.items()})
