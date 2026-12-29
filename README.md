# Reusable density control for inverse materials design with materials language models

**Can Polat<sup>1</sup>, Mustafa Kurban<sup>2,3,&#42;</sup>, Erchin Serpedin<sup>1</sup> and Hasan Kurban<sup>4,&#42;</sup>**

<sup>1</sup> Department of Electrical and Computer Engineering, Texas A&M University, College Station, TX, USA<br>
<sup>2</sup> Department of Electrical and Computer Engineering, Texas A&M University at Qatar, Doha, Qatar<br>
<sup>3</sup> Department of Prosthetics and Orthotics, Ankara University, Ankara, Turkey<br>
<sup>4</sup> College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar

<sup>&#42;</sup> Corresponding authors — Mustafa Kurban (<kurbanm@ankara.edu.tr>) and Hasan Kurban (<hkurban@hbku.edu.qa>)

## Abstract

Materials screening requires several chemically distinct candidates that meet a design requirement, so that further calculations can assess their suitability for an application. We introduce MatTune, a compact materials language model with 5.2 million neural parameters. MatTune combines density-conditioned generation guided by remaining mass and charge balance with optional bounded changes to integer atom counts. At fixed cell volume, these changes have a calculable effect on density, allowing the method to retain qualifying proposals and correct others while checking charge balance, electronegativity ordering and volume per atom. Before count correction, MatTune supplied 37.46 distinct screened formulas per 64 attempts across ten requested densities, nearly twice the 19.13 supplied by a 61.6-million-parameter density-conditioned baseline. Applying the same correction to both generators increased these yields to 42.53 and 32.47, respectively. Allowing paired count changes increased shortlist yield by 4.16% for MatTune over single-count correction while improving density accuracy. These results show how bounded composition changes can turn generated proposals into a larger set of targeted, chemically screened options for structural assessment.

## Verify the results

Run from the repository root with Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --python 3.13 --extra crystal
uv run --no-sync mattune verify --results results
uv run --no-sync python -m experiments.density_control.development
uv run --no-sync python -m pytest
```

Verification runs locally using the supplied evidence. It checks the file inventory, repeats guidance selection, scores both generators before and after count correction, recomputes uncertainty and checks the structural endpoints. No model weights or MP-20 download are needed for this step.

The development comparison command reproduces both panels of Supplementary Table S1 from [archived proposals](results/development_comparison/). Only the matched density-conditioned model and its remaining-mass variant isolate the effect of mass feedback. The validation results below use ten separate requests.

## Screened formulas per 64 attempts

| Generator | Unedited | Single count | With paired fallback |
|---|---:|---:|---:|
| MatTune | 37.46 ± 1.24 | 40.83 ± 1.03 | 42.53 ± 1.04 |
| CrystaLLM-π | 19.13 ± 0.41 | 27.56 ± 0.46 | 32.47 ± 0.78 |

A formula counts once per batch if its density is within 10% of the request and it passes charge balance, electronegativity ordering and volume-per-atom screens. Each replicate averages ten requests with four batches per request. Values are means ± sample standard deviations across three independently trained MatTune models or three sampling streams from one released CrystaLLM-π checkpoint.

On a separate development panel, 18 of 36 unedited MatTune candidates and 23 of 36 CrystaLLM-π candidates retained the requested density after identical site placement and relaxation. All 36 CrystaLLM-π candidates passed with native coordinates. See the [structural analysis](docs/structure.md) for the convergence and geometry criteria.

## Pretrained checkpoints

Generate density-targeted proposals on CPU with the three MatTune checkpoints and shared guidance from [Hugging Face](https://huggingface.co/kurbanintelligencelab/MatTune). The [CPU quickstart](https://huggingface.co/kurbanintelligencelab/MatTune#cpu-quickstart) shows how to download seed 0 and generate 64 attempts at 3 g/cm³ without training or downloading MP-20.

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

If you use MatTune, please cite the [arXiv preprint](https://arxiv.org/abs/2612.25489).

```bibtex
@article{polat2026reusable,
  title={Reusable density control for inverse materials design with materials language models},
  author={Polat, Can and Kurban, Mustafa and Serpedin, Erchin and Kurban, Hasan},
  journal={arXiv preprint arXiv:2612.25489},
  year={2026}
}
```

Licensed under the [MIT License](LICENSE).
