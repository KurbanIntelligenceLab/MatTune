"""Generate or reparse the CrystaLLM-π proposals in the upstream environment."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
from types import SimpleNamespace
import warnings

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/external_comparison.json"


def sites(text):
    from _utils._generating.postprocess import postprocess
    from _utils.processing import cif_parser

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cell = cif_parser(postprocess(text)).parse_structures(primitive=False, on_error="raise")[0]
        counts, volume = cell.composition.get_el_amt_dict(), float(cell.volume)
        if not counts or not math.isfinite(volume) or volume <= 0:
            raise ValueError("Invalid cell")
        return dict(counts=counts, volume=volume)
    except Exception as exc:
        return dict(error=type(exc).__name__)


def prompt(target, model):
    from _utils._generating.make_prompts import create_manual_prompts
    from _utils.direct_gen import build_formula_condition_map

    encoded = build_formula_condition_map([None], [f"{target},0.0"], model)[0]
    values = [float(x) for x in encoded.split(",")]
    frame = create_manual_prompts(compositions=[None], condition_lists=[values], level="level_1", mode="paired")
    if values != [round(target / 25.494, 4), 0.0] or list(frame["Prompt"]) != ["<bos>\ndata_["]:
        raise ValueError(f"Unexpected upstream prompt for {target}")
    return values, frame


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def check_files(upstream, weights, cfg):
    if git(upstream, "rev-parse", "HEAD") != cfg["source"] or git(upstream, "status", "--porcelain", "-uno"):
        raise ValueError("Expected a clean checkout of the recorded CrystaLLM-π source")
    for name, expected in cfg["sha256"].items():
        if weights is None and name != "uv.lock":
            continue
        path = (upstream if name == "uv.lock" else weights) / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {path}")


def generate(upstream, weights, output, grid, prompts):
    import torch
    from _utils._generating import workers
    from _utils._generating.generate_cifs import build_generation_kwargs, get_model_max_length

    if torch.cuda.is_available():
        raise RuntimeError("Use a CPU environment to reproduce the recorded sampling protocol")
    cfg = grid["pi"]
    torch.set_num_threads(grid["pi_threads"])
    workers.init_worker(str(weights), str(upstream / "_utils/HF-cif-tokenizer"), "PKV")
    if workers.init_error is not None:
        raise workers.init_error
    if workers.model.training or workers.model.dtype != torch.float32:
        raise ValueError("Expected an FP32 model in evaluation mode")
    if sum(p.numel() for p in workers.model.parameters()) != cfg["parameters"]:
        raise ValueError("Unexpected parameter count")
    length = get_model_max_length(str(weights), "PKV")
    args = SimpleNamespace(**cfg["sampling"], gen_max_length=1024)
    kwargs = build_generation_kwargs(args, workers.tokenizer, length)
    if length != 1024 or kwargs != cfg["sampling"]:
        raise ValueError("Unexpected decoding configuration")
    if output is None:
        return
    commit = git(ROOT, "rev-parse", "HEAD")
    folder = output / "pi"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in grid["seeds"]:
        for j, target in enumerate(grid["targets"]):
            path = folder / f"s{seed}-t{target:g}.json.gz"
            condition, frame = prompts[target]
            seeds = [grid["pi_base"] + 100 * seed + 10 * j + b for b in range(grid["blocks"])]
            meta = dict(arm="CrystaLLM-π", seed=seed, target=target, sampling_seeds=seeds, condition=condition,
                        precision="float32", torch=str(torch.__version__), threads=grid["pi_threads"],
                        checkpoint_sha256=cfg["sha256"]["model.safetensors"], git_commit=commit,
                        config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest())
            if path.exists():
                with gzip.open(path) as f:
                    saved = json.load(f)
                if saved["meta"] != meta or len(saved["rows"]) != 256 or len(saved["cifs"]) != 256:
                    raise ValueError(f"Incompatible partial run at {path}")
                continue
            cifs = []
            for key in seeds:
                batch = workers.generate_on_gpu(0, frame, kwargs, SimpleQueue(), 0, 1, "PKV", 0, "none", 0, 1, key)
                if len(batch) != grid["batch"]:
                    raise ValueError("Incomplete CrystaLLM-π batch")
                cifs.extend(row["Generated CIF"] for row in batch)
            with gzip.open(path, "xt") as f:
                json.dump(dict(meta=meta, cifs=cifs, rows=[sites(c) for c in cifs]), f, allow_nan=False)
            print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["audit", "check", "generate"])
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "generate" and (not args.weights or not args.output):
        parser.error("generate requires --weights and --output")
    grid = json.loads(CONFIG.read_text())
    upstream = args.upstream.resolve()
    check_files(upstream, args.weights, grid["pi"])
    sys.path.insert(0, str(upstream))
    prompts = {t: prompt(t, grid["pi"]["model"]) for t in grid["targets"]}
    if args.mode == "generate":
        generate(upstream, args.weights, args.output, grid, prompts)
    elif args.mode == "audit":
        folder = args.output or ROOT / "results/external_comparison"
        total = 0
        for seed in grid["seeds"]:
            for target in grid["targets"]:
                path = folder / "pi" / f"s{seed}-t{target:g}.json.gz"
                with gzip.open(path) as f:
                    data = json.load(f)
                if len(data["cifs"]) != 256 or [sites(c) for c in data["cifs"]] != data["rows"]:
                    raise ValueError(f"CIF replay failed at {path}")
                total += len(data["cifs"])
        print(f"Reparsed {total} CIFs including failed draws")
    else:
        if args.weights:
            generate(upstream, args.weights, None, grid, prompts)
        print("Verified source, input hashes and prompts")


if __name__ == "__main__":
    main()
