# Numerical evidence

The [index](index.json) maps each experiment to its runner, settings and summary. The [manifest](manifest.json) covers every other JSON and gzip-compressed JSON file in this directory. SHA-256 values in the manifest describe the released bytes. Source hashes inside derived records identify the archived inputs used to construct them. The archived inputs are unnecessary for saved-result verification.

## Development and calibration

- [materials_inputs.json](density_control/materials_inputs.json) records the MP-20 splits, preprocessing counts, initial network size and volume-per-atom limits.
- [calibration.json](density_control/calibration.json) contains the 72 training structures reserved for volume calibration and the 24 separate diagnostic records. Only the 70 valid calibration outcomes set the scale and scatter.
- [selection.json](density_control/selection.json) gives the development requests and per-seed summaries. The four compressed files beside it store compositions and volumes, with nulls for failed attempts. Each contains 30 groups of 256 attempts. The [selection rule](../src/mattune/evaluation/selection.py) uses these records to choose among the three settings compared with the control.

## Development ablation and generator comparison

Run the [development replay](../experiments/density_control/development.py) from the repository root to check the manifest, recompute the [saved summaries](development_comparison/summary.json) and print both comparisons.

```sh
uv run --no-sync python -m experiments.density_control.development
```

The first table compares the [matched density-only control](development_comparison/matched.json.gz) with [remaining-mass feedback](development_comparison/mass.json.gz) and [revised MatTune](density_control/calibrated.json.gz). The first two models share the training setup. Revised MatTune includes several additional changes. The hit rate counts proposals within ±10% of the requested density. Strict chemistry counts all proposals passing the three screens and common-state charge balance, regardless of density. Both rates include repeats and count failed draws as misses.

The second table compares [original MatTune](development_comparison/original.json.gz), revised MatTune and [CrystaLLM-π](development_comparison/pi.json.gz) before and after single and paired count correction. The original MatTune checkpoints were trained on CUDA and resampled for this comparison. The matched control was trained on MPS alongside the remaining-mass model. Strict yield counts distinct in-band reduced formulas passing strict chemistry per batch of 64. MAE and best-of-16 errors are in g/cm³.

Each archive stores ordered pairs of element counts and cell volume (Å³), with nulls for failed draws. Each replicate covers the [ten development requests](../configs/density_control.json) with four consecutive batches of 64 per request. The MatTune records use the first 256 attempts per request from stream 927181. CrystaLLM-π uses one checkpoint with separate sampling seeds and a source hash for each batch. The replay starts from parsed compositions and volumes. It reports means and sample standard deviations across three replicate means. These requests informed model selection. The independent validation results follow below.

## Validation

[comparison.json](external_comparison/comparison.json) contains both generators and the complete validation grid. In `full`, each generator has `records` indexed by replicate and request. Use `all.mean` and `all.sd` for the main comparison and `all.per_target` for the per-request yield and density error curves. The `raw`, `single` and `paired` stages use the same proposals. The `low` group covers the four lowest validation densities. The `primary` and `overall` intervals use the original batch resampling protocol.

The [MatTune](external_comparison/mattune/) and [CrystaLLM-π](external_comparison/pi/) archives each contain 30 files named `s{replicate}-t{density}.json.gz`. Each file has four ordered batches of 64 attempts. MatTune records include tokens. CrystaLLM-π records include generated CIFs and the parsed site counts and volumes. The [workload record](count_correction/workload.json) counts candidate assignments and calls to chemistry screening for the two search stages. See [validation](../docs/validation.md) for denominators, uncertainty and regeneration instructions.

## Structural follow-up

[slots.json.gz](structural_relaxation/slots.json.gz) contains the unedited development batches, selected proposals, starting cells, placement decisions and relaxed endpoints. The [summary](structural_relaxation/summary.json) gives five groups of 36 outcomes each. The [source record](structural_relaxation/provenance.json) identifies the input hashes and simulation environment. See [structural follow-up](../docs/structure.md) to verify donor selection and terminal forces or rerun the calculations.
