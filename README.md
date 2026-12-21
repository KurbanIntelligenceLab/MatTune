# MatTune

**Density-targeted composition and cell generation with autoregressive models**

Can Polat, Mustafa Kurban, Erchin Serpedin and Hasan Kurban

MatTune generates a unit cell and an integer chemical formula for a requested density. Once the cell fixes the volume, the model can track how much mass remains to reach the target. It uses that information, charge balance and a calibrated volume estimate to guide sampling.

An optional search changes one or two atom counts while preserving the cell and element identities. It leaves qualifying proposals untouched and returns at most one candidate per draw. Each candidate still needs atomic placement and structural assessment.

## Verify the results

Run from the repository root with Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --python 3.13 --extra crystal
uv run --no-sync mattune verify --results results
uv run --no-sync python -m pytest
```

Verification runs locally using the supplied evidence. It checks the file inventory, repeats guidance selection, scores both generators before and after count correction, recomputes uncertainty and checks the structural endpoints. No model weights or MP-20 download are needed for this step.

## Screened formulas per 64 attempts

| Generator | Unedited | Single count | With paired fallback |
|---|---:|---:|---:|
| MatTune | 37.46 ± 1.24 | 40.83 ± 1.03 | 42.53 ± 1.04 |
| CrystaLLM-π | 19.13 ± 0.41 | 27.56 ± 0.46 | 32.47 ± 0.78 |

A formula counts once per batch if its density is within 10% of the request and it passes charge balance, electronegativity ordering and volume-per-atom screens. Each replicate averages ten requests with four batches per request. Values are means ± sample standard deviations across three independently trained MatTune models or three sampling streams from one released CrystaLLM-π checkpoint.

On a separate development panel, 18 of 36 unedited MatTune candidates and 23 of 36 CrystaLLM-π candidates retained the requested density after identical site placement and relaxation. All 36 CrystaLLM-π candidates passed with native coordinates. See the [structural analysis](docs/structure.md) for the convergence and geometry criteria.

## Train and generate

Follow the [input instructions](docs/reproducibility.md#mp-20-inputs) to set `MATTUNE_DATA_DIR`. This example trains one model, fits the shared guidance and produces 64 proposals at 3 g/cm³. Choose a device available on your machine.

```sh
uv run --no-sync mattune train --device mps --seed 0 --out development/checkpoints/model-0.pt
uv run --no-sync python -m experiments.density_control.fit \
  --checkpoint development/checkpoints/model-0.pt --out development/checkpoints/guidance.json
uv run --no-sync mattune generate --checkpoint development/checkpoints/model-0.pt \
  --guidance development/checkpoints/guidance.json --target 3 --attempts 64 \
  --output development/candidates.json
```

The [quickstart](docs/quickstart.md) also shows how to correct saved proposals without training. The [reproducibility guide](docs/reproducibility.md) covers the full three-seed workflow.

## Layout

| Directory | Contents |
|---|---|
| [src/mattune](src/mattune/) | Model, guidance, sampling, screening, correction and evaluation |
| [experiments](experiments/README.md) | Training inputs, guidance selection, comparison and relaxation commands |
| [results](results/README.md) | Numerical evidence, record index and SHA-256 manifest |
| [configs](configs/) | Development and validation requests, sampling settings and correction rules |
| [tests](tests/) | Regression tests for the model and saved experiments |
| [docs](docs/) | Installation and reproduction instructions |

Local datasets, model checkpoints, fitted coefficients and new run outputs stay outside version control.

## Citation

If you use this software, please cite MatTune:

```bibtex
@misc{mattune,
  author = {Polat, Can and Kurban, Mustafa and Serpedin, Erchin and Kurban, Hasan},
  title = {MatTune},
  note = {Software, version 0.1.0},
  url = {https://github.com/KurbanIntelligenceLab/MatTune}
}
```

Licensed under the [MIT License](LICENSE).
