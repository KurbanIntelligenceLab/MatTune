# MatTune

Density-targeted composition and cell generation with autoregressive models.

Can Polat, Mustafa Kurban, Erchin Serpedin and Hasan Kurban

MatTune combines a density-conditioned generator with screened single-count correction and a paired-count fallback. Each neural proposal returns one candidate, retaining its cell and element identities. Qualifying candidates are preserved. The output is a composition and cell for structural follow-up. Local KL-projection controls and finite-sequence experiments are also included.

## Install

```sh
uv sync --locked --no-dev --extra crystal
uv run --no-sync mattune --help
```

The distribution and Python import package are both named `mattune`. Run the examples from the repository root. Model weights and MP-20 input files are local inputs and are not distributed in this repository.

## Train and generate

```sh
export MATTUNE_DATA_DIR=/path/to/mp20
uv run --no-sync mattune train --seed 0 --steps 6000 --device cuda \
  --out development/checkpoints/conditioned-0.pt
uv run --no-sync mattune generate \
  --checkpoint development/checkpoints/conditioned-0.pt \
  --target 3 --attempts 64 --device cuda --output development/candidates.json
```

Training expects `mp20_train.csv`; held-out evaluation also uses `mp20_val.csv`. Use the same MP-20 splits and preprocessing recorded in `results/density_control/materials_inputs.json`. Repeat training with seeds 1 and 2 for the three-seed protocol. Generation applies single-count correction followed by the paired fallback; `--without-correction`, `--single-only` and `--ceiling` select the corresponding controls or a maximum-density request.

Correct existing proposals without resampling:

```sh
uv run --no-sync mattune correct \
  --input results/count_correction/replicate-s0-t3-off.json.gz \
  --target 3 --output development/corrected.json
```

## Verify saved results

```sh
uv run --no-sync mattune verify --results results
uv run --no-sync python experiments/count_correction/verify.py
uv run --no-sync python experiments/external_comparison/verify.py
```

Verification checks artifact integrity, reconstructs numerical summaries, and replays the correction rules on saved proposals across three seeds. It does not train or sample models. The external audit checks the recorded CrystaLLM-π comparison. See [experiment instructions](experiments/README.md) for protocols and data layout.

## Layout

| Directory | Contents |
|---|---|
| `src/mattune/` | Reusable model, generation, correction, screening, projection and verification code |
| `experiments/` | Experiment runners, protocols and verification scripts |
| `results/` | JSON/JSON.gz evidence organized by scientific question, with one integrity manifest |
| `development/` | Ignored local work, including manuscripts, figures, tables, inputs and checkpoints |

Historical JSON records retain their original script names and hashes as provenance; executable imports now use `mattune`. The `CPT_DATA_DIR` and `CPT_RESULTS_DIR` environment variables remain accepted as fallbacks for existing local workflows. Manuscripts, PDFs, LaTeX files, figure/table scripts and model binaries are excluded from the public package.

See [quickstart](docs/quickstart.md), [reproducibility](docs/reproducibility.md), and the [result index](results/index.json). Software citation metadata is in `CITATION.cff`.

Licensed under the [MIT License](LICENSE).
