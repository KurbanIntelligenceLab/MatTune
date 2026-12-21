# Numerical evidence

The [index](index.json) maps each experiment to its runner, settings and summary. The [manifest](manifest.json) covers every other JSON and gzip-compressed JSON file in this directory. SHA-256 values in the manifest describe the released bytes. Source hashes inside derived records identify the archived inputs used to construct them. The archived inputs are unnecessary for saved-result verification.

## Development and calibration

- [materials_inputs.json](density_control/materials_inputs.json) records the MP-20 splits, preprocessing counts, initial network size and volume-per-atom limits.
- [calibration.json](density_control/calibration.json) contains the 72 training structures reserved for volume calibration and the 24 separate diagnostic records. Only the 70 valid calibration outcomes set the scale and scatter.
- [selection.json](density_control/selection.json) gives the development requests and per-seed summaries. The four compressed files beside it store compositions and volumes, with nulls for failed attempts. Each contains 30 groups of 256 attempts. The [selection rule](../src/mattune/evaluation/selection.py) uses these records to choose among the three settings compared with the control.

## Validation

[comparison.json](external_comparison/comparison.json) contains both generators and the complete validation grid. In `full`, each generator has `records` indexed by replicate and request. Use `all.mean` and `all.sd` for the main comparison and `all.per_target` for the per-request yield and density error curves. The `raw`, `single` and `paired` stages use the same proposals. The `low` group covers the four lowest validation densities. The `primary` and `overall` intervals use the original batch resampling protocol.

The [MatTune](external_comparison/mattune/) and [CrystaLLM-π](external_comparison/pi/) archives each contain 30 files named `s{replicate}-t{density}.json.gz`. Each file has four ordered batches of 64 attempts. MatTune records include tokens. CrystaLLM-π records include generated CIFs and the parsed site counts and volumes. The [workload record](count_correction/workload.json) counts candidate assignments and calls to chemistry screening for the two search stages. See [validation](../docs/validation.md) for denominators, uncertainty and regeneration instructions.

## Structural follow-up

[slots.json.gz](structural_relaxation/slots.json.gz) contains the unedited development batches, selected proposals, starting cells, placement decisions and relaxed endpoints. The [summary](structural_relaxation/summary.json) gives five groups of 36 outcomes each. The [source record](structural_relaxation/provenance.json) identifies the input hashes and simulation environment. See [structural follow-up](../docs/structure.md) to verify donor selection and terminal forces or rerun the calculations.
