# Validation at ten density requests

The comparison holds the proposal budget fixed. Each generator supplies four consecutive batches of 64 attempts at each of ten requested densities in three replicates, for 7,680 attempts per generator. MatTune uses three training seeds. CrystaLLM-π uses three sampling streams from one checkpoint. Failed draws and repeated formulas consume attempts.

## Replay the numerical results

Run these commands at the repository root after installing the crystal dependencies. The first checks all recorded summaries. The second writes a new report from the saved proposals. Neither needs weights, training data or the upstream parser.

```sh
uv run --no-sync python -m experiments.external_comparison.verify
uv run --no-sync python -m experiments.external_comparison.score \
  --output development/runs/scores.json
```

The [validation archive](../results/external_comparison/) groups attempts by generator, replicate and request. MatTune files contain token sequences and decoded compositions and cells. CrystaLLM-π files retain the generated CIF text and site-derived counts and volumes in batch order. Each file records the SHA-256 hashes of the original input archives. The [comparison](../results/external_comparison/comparison.json) contains the sampling protocol, source hashes and numerical records for both generators.

Read `full[generator].records[replicate][request]` for the three search stages and raw batch counts. The `low` and `all` groups contain totals, request averages, replicate averages, means and sample standard deviations. The primary endpoint uses the unedited strict chemistry pass rate at 1.625, 2.25, 3.25 and 4.75 g/cm³. The two-sided 95% interval resamples four batches with replacement within each generator, request and replicate 10,000 times. This quantifies variation across batches at fixed models and requests.

## Count search and scoring

Both generators use the same optional search on their original proposals. A qualifying candidate passes the charge, electronegativity and volume-per-atom screens and lies within ±10% of the request. A single edit may reduce error without reaching the band. The paired fallback starts from the original counts and must improve the incumbent and reach the band. Both stages preserve element identities and cell volume. Edited counts must remain positive and may exceed the tokenizer limits.

Yield counts distinct qualifying reduced formulas within a batch of 64. Strict yield additionally requires common-state charge balance. The strict screen never selects an edit. Chemistry pass rates ignore density, and hit rates ignore chemical screening. Mean absolute density error uses decoded attempts. Best-of-16 uses the closest decoded proposal in each consecutive group of 16. Every recorded group had a decode. Each request has equal weight when summarizing a replicate.

The [workload](../results/count_correction/workload.json) counts positive-count assignments examined and chemistry requests including cache hits. The paired entry gives incremental work after single-count search. To print the per-stage counts after replay, run `uv run --no-sync python -m experiments.count_correction.verify`.

## Regenerate MatTune proposals

Use three trained checkpoints in seed order and the shared fitted guidance file. The [configuration](../configs/external_comparison.json) fixes the requests, sampling streams, batch sizes and bootstrap seed.

```sh
uv run --no-sync python -m experiments.external_comparison.generate_mattune \
  --checkpoints development/checkpoints/model-0.pt development/checkpoints/model-1.pt development/checkpoints/model-2.pt \
  --guidance development/checkpoints/guidance.json --output development/runs/validation
```

## Reparse or regenerate CrystaLLM-π proposals

Use the [upstream code](https://github.com/C-Bone-UCL/CrystaLLM-pi/tree/46abab4d9fc2357f16d72e9f62dd6c20853595f4) in its own locked Python environment. Its pymatgen requirements differ from MatTune's. The audit command reparses the unrelaxed structures without reducing them to primitive cells and checks the recorded parser failures. It requires no checkpoint.

```sh
UP=development/CrystaLLM-pi
git clone https://github.com/C-Bone-UCL/CrystaLLM-pi.git "$UP"
git -C "$UP" checkout --detach 46abab4d9fc2357f16d72e9f62dd6c20853595f4
uv sync --project "$UP" --locked --no-dev
"$UP/.venv/bin/python" experiments/external_comparison/generate_pi.py audit --upstream "$UP"
```

For sampling, obtain the [density checkpoint](https://huggingface.co/c-bone/CrystaLLM-pi_density/tree/2c09242c92e915f15b5c04a03f3b81350eda4ca4). The runner checks the source revision and file hashes before loading the model. Use CPU FP32, level-1 prompts, normalized density rounded to four decimal places and zero energy above hull. Each prompt returns 64 draws with temperature 1, top-k 15, top-p 0.95 and a maximum length of 1,024 tokens.

```sh
WEIGHTS=development/checkpoints/pi-weights
"$UP/.venv/bin/hf" download c-bone/CrystaLLM-pi_density \
  model.safetensors config.json tokenizer_config.json \
  --revision 2c09242c92e915f15b5c04a03f3b81350eda4ca4 --local-dir "$WEIGHTS"
HF_HUB_OFFLINE=1 "$UP/.venv/bin/python" experiments/external_comparison/generate_pi.py check \
  --upstream "$UP" --weights "$WEIGHTS"
HF_HUB_OFFLINE=1 "$UP/.venv/bin/python" experiments/external_comparison/generate_pi.py generate \
  --upstream "$UP" --weights "$WEIGHTS" --output development/runs/validation
uv run --no-sync python -m experiments.external_comparison.score \
  --inputs development/runs/validation --output development/runs/validation/scores.json
```

Sampling can be resumed with the same arguments. Each generator checks existing request metadata and batch lengths before reusing files. Use a fresh output directory when changing inputs.
