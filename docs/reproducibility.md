# Reproducing the experiments

Run commands from the repository root. The locked dependencies and Python 3.13 support the saved-result checks. Use new paths under `development/` for generated outputs.

## Replay saved evidence

```sh
uv sync --locked --python 3.13 --extra crystal
uv run --no-sync mattune verify --results results
uv run --no-sync python -m experiments.external_comparison.score --output development/runs/scores.json
uv run --no-sync python -m pytest
```

The first check covers the [evidence inventory](../results/manifest.json), development selection, all validation proposals, both search stages and structural retention. The scoring command writes the per-request and per-replicate values, uncertainty intervals and search counts. It needs neither generator checkpoint. To check an installed wheel outside the checkout, pass the absolute path of the accompanying `results` directory to `mattune verify --results`.

## MP-20 inputs

Use the [CDVAE MP-20 splits](https://github.com/txie-93/cdvae/tree/f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea/data/mp_20). The CSV files originate from the Materials Project. Review the source terms before use or redistribution. The following commands download missing inputs into the ignored `data/` directory.

```sh
export MATTUNE_DATA_DIR="$PWD/data"
mkdir -p "$MATTUNE_DATA_DIR"
base=https://raw.githubusercontent.com/txie-93/cdvae/f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea/data/mp_20
for split in train val test; do
  file="$MATTUNE_DATA_DIR/mp20_${split}.csv"
  test -e "$file" || curl -fL "$base/$split.csv" -o "$file"
done
uv run --no-sync python -m experiments.density_control.inputs
```

The checker validates all three file hashes, duplicate identifiers and CIF strings, the 26,910 retained training rows, token and density arrays, and packing limits. Training and guidance fitting use only the training CSV. The [input record](../results/density_control/materials_inputs.json) gives the split counts and SHA-256 values.

## Train and select guidance

The reported training runs used Apple MPS. CPU and CUDA are also supported. Hardware, library versions and floating-point differences can change retrained weights and sampled tokens.

```sh
for seed in 0 1 2; do
  uv run --no-sync mattune train --device mps --seed "$seed" \
    --out "development/checkpoints/model-$seed.pt"
done
uv run --no-sync python -m experiments.density_control.fit \
  --checkpoint development/checkpoints/model-0.pt --out development/checkpoints/guidance.json
uv run --no-sync python -m experiments.density_control.selection \
  --checkpoints development/checkpoints/model-0.pt development/checkpoints/model-1.pt development/checkpoints/model-2.pt \
  --guidance development/checkpoints/guidance.json --out development/runs/selection
```

The [model guide](model.md) describes the two training stages and volume calibration. The selection runner generates the four settings for all three seeds to reproduce the archived comparison. The decision first checks the seed-0 criterion, then the pooled criteria. The control omits both additional scores. The other settings add charge uncertainty with mass precision alone, with unscaled volume or with calibrated volume. The order of preference among qualifying settings is calibrated volume, unscaled volume, then precision alone.

## Evaluate the selected model

The [validation guide](validation.md) covers generation, the external checkpoint, CIF parsing and joint scoring. Keep the ten development requests separate from the ten validation requests. Each validation generator contributes 7,680 attempts, including failures and repeats. The [structural guide](structure.md) covers donor selection, force checks and fresh CHGNet relaxation on the separate development panel.
