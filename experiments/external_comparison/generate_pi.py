"""Generate fixed-budget density requests with the pinned CrystaLLM-pi release."""
import argparse
import gzip
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from queue import SimpleQueue

import torch
from _utils._generating import workers
from _utils._generating.generate_cifs import build_generation_kwargs, get_model_max_length
from _utils._generating.make_prompts import create_manual_prompts
from _utils.direct_gen import build_formula_condition_map

from mattune.common.paths import RESULTS, CHECKPOINTS
ROOT = RESULTS / "external_comparison"
from mattune.common.runs import output_directory, prepare_output
OUT = output_directory("external_comparison")
WEIGHTS = CHECKPOINTS / "pi-weights"
MODEL = "c-bone/CrystaLLM-pi_density"
from mattune.common.config import experiment_config
CONFIG = experiment_config("external_comparison")
TARGETS = tuple(CONFIG["targets"])
SEEDS = tuple(CONFIG["sampling_seeds"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    prepare_output(OUT)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    workers.init_worker(str(WEIGHTS), str(CHECKPOINTS.parent / "CrystaLLM-pi/_utils/HF-cif-tokenizer"), "PKV")
    if workers.init_error is not None:
        raise workers.init_error
    context = get_model_max_length(str(WEIGHTS), "PKV")
    assert context == 1024
    batch = 4 if smoke else CONFIG["attempts"]
    settings = SimpleNamespace(gen_max_length=context, top_k=CONFIG["top_k"], top_p=CONFIG["top_p"], temperature=CONFIG["temperature"],
                               do_sample=True, num_return_sequences=batch)
    kwargs = build_generation_kwargs(settings, workers.tokenizer, context)
    sha = hashlib.sha256((WEIGHTS / "model.safetensors").read_bytes()).hexdigest()
    folder = OUT / ("smoke" if smoke else "raw")
    folder.mkdir(exist_ok=True)
    for seed in ((361700,) if smoke else SEEDS):
        for index, target in enumerate((5,) if smoke else TARGETS):
            out = folder / f"s{seed}-t{target:g}.json.gz"
            if out.exists():
                with gzip.open(out, "rt") as f:
                    saved = json.load(f)
                assert len(saved["cifs"]) == batch and saved["weight_sha256"] == sha
                continue
            cond = build_formula_condition_map([None], [f"{target},0.0"], MODEL)[0]
            values = [float(x) for x in cond.split(",")]
            assert values == [round(target / 25.494, 4), 0.0]
            frame = create_manual_prompts(compositions=[None], condition_lists=[values], level="level_1", mode="paired")
            prompt = frame.iloc[0]["Prompt"]
            assert prompt == "<bos>\ndata_[" and len(frame) == 1
            seed_call = seed * 10 + index
            torch.cuda.synchronize()
            begin = time.monotonic()
            rows = workers.generate_on_gpu(0, frame, kwargs, SimpleQueue(), 0, 1, "PKV", 0,
                                          "none", 0, 1, seed_call)
            torch.cuda.synchronize()
            seconds = time.monotonic() - begin
            assert len(rows) == batch
            rec = dict(seed=seed, sampling_seed=seed_call, target=target, condition=values, prompt=prompt,
                       weight_sha256=sha, seconds=seconds, kwargs=kwargs,
                       cifs=[x["Generated CIF"] for x in rows])
            temp = out.with_suffix(".part")
            with gzip.open(temp, "wt") as f:
                json.dump(rec, f, allow_nan=False)
            os.replace(temp, out)
            print(seed, target, len(rows), round(seconds, 2), flush=True)


if __name__ == "__main__":
    main()
