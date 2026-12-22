# Quickstart

Install from the repository root.

```sh
uv sync --locked --python 3.13 --extra crystal
uv run --no-sync mattune --help
uv run --no-sync mattune verify --results results
```

## Correct a saved batch

The file below contains four batches of 64 attempts at 1.625 g/cm³ from seed 0.

```sh
uv run --no-sync mattune correct \
  --input results/external_comparison/mattune/s0-t1.625.json.gz \
  --target 1.625 --output development/corrected.json
```

The output preserves each original proposal in `raw_rows` and its result at the same index in `rows`. A failed decode occupies its original slot. Edited formulas can exceed the training vocabulary's count range, so the output stores their integer counts directly. The original tokens remain in `raw_rows`.

```sh
uv run --no-sync python -c 'import json; d=json.load(open("development/corrected.json")); print([d[k][182]["formula_counts"] for k in ("raw_rows","rows")])'
```

This example changes O₁₂S₁₂ to O₁₁S₁₁ at fixed volume. Use `--single-only` for the single-count comparison. Supply a new output path for every run.

## Generate new candidates

Use the [training example](../README.md#train-and-generate) to produce a checkpoint and guidance file. The generator accepts a density in g/cm³ and supports `--device cpu`, `mps` or `cuda`. It applies the paired fallback by default. Use `--without-correction` for raw draws or `--single-only` for one-element edits. The evaluation uses a separate deterministic sampling stream for each training seed and request. Use the [validation runners](validation.md) to reproduce that stream.
