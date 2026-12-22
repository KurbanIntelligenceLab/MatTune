# Training and sampling MatTune

Use the repository root for these commands. The network, shared guidance coefficients and MP-20 CSV files stay local. The [saved results](../results/README.md) can be verified without training a network.

## Train the three networks

Set `MATTUNE_DATA_DIR` to the directory containing `mp20_train.csv`, `mp20_val.csv` and `mp20_test.csv`. The input audit checks the [split hashes](../results/density_control/materials_inputs.json), duplicate IDs and CIFs, token identities and packing window. Only the training CSV enters the model fit.

```sh
uv sync --locked --extra crystal
export MATTUNE_DATA_DIR=/path/to/mp20
uv run --no-sync python -m experiments.density_control.inputs
for seed in 0 1 2
do
  uv run --no-sync mattune train --seed "$seed" --device mps \
    --out "development/checkpoints/model-$seed.pt"
done
```

The reported runs used FP32 on Apple MPS. The trainer also accepts `cpu` and `cuda`. Different hardware and libraries can change training trajectories. Each seed uses its own initialization and batches of 128 sampled with replacement. Each command saves the final network after both stages.

1. The six-layer transformer has 5,199,732 parameters. It conditions the first token on standardized encoded density. Once the cell closes, it adds a learned vector multiplied by the inverse hyperbolic sine of remaining mass in atomic mass units. The initial 6,000 steps use grammar-masked cross-entropy and AdamW with 300 warmup steps to 0.0003.
2. The next 800 steps add three trainable count coefficients for mass proximity, charge balance and their product. All 26,910 training rows remain in the sampler. Cell, element and stoichiometry decisions are weighted using 6,307 charge-balanced rows under the most frequent nonzero state per element. The optimizer resets and warms up over 40 steps to 0.00006 for the network and 0.01 for the three coefficients. Both stages clip the gradient norm at 1.

## Fit shared guidance

Run once, using the same guidance file for all three seeds. The checkpoint supplies the vocabulary, atomic masses and charge information used to construct the features. Completion preferences use a uniform reference over legal tokens. Their fit combines masked likelihood with pairwise comparisons against alternative counts at a common midpoint mass. Separate fits compare the last element with mass-matched alternatives and account for multiple oxidation states.

```sh
uv run --no-sync python -m experiments.density_control.fit \
  --checkpoint development/checkpoints/model-0.pt \
  --out development/checkpoints/guidance.json
```

The volume model reserves 96 reduced formulas by deterministic hash order. All occurrences of those formulas are excluded from the positive regression on the 26,805 remaining rows. In the [archived relaxation records](../results/density_control/calibration.json), 70 of the first 72 structures converged and passed the geometric check. Their log volume ratios set the multiplicative scale and scatter. The last 24 are diagnostics only. The shared fit uses these frozen records by default.

## Recompute the training relaxation records

This optional step runs 96 independent CPU relaxations using the [placement and relaxation implementation](structure.md). It requires the structure dependencies and can change numerical results across platforms. Keep this local fit separate from the one using archived records.

```sh
uv sync --locked --extra crystal --extra structure
uv run --no-sync python -m experiments.density_control.calibrate \
  --output development/calibration.json
uv run --no-sync python -m experiments.density_control.fit \
  --checkpoint development/checkpoints/model-0.pt \
  --calibration development/calibration.json \
  --out development/checkpoints/local-guidance.json
```

## Reproduce guidance selection

The [development grid](../configs/density_control.json) uses four settings, three training seeds and 256 attempts per request. The control omits both additional scores. The other settings combine a charge-weighted precision score with a second score using mass precision alone, unscaled volume or calibrated volume. The [selection rule](../src/mattune/evaluation/selection.py) checks the low-density chemistry gains and safeguards for density error, hit rate and corrected strict yield. The selected setting was calibrated volume.

```sh
uv run --no-sync python -m experiments.density_control.selection \
  --checkpoints development/checkpoints/model-0.pt development/checkpoints/model-1.pt development/checkpoints/model-2.pt \
  --guidance development/checkpoints/guidance.json --out development/selection
```

## Generate candidates

The target is in g/cm³. The output records every attempt, including failures. The default search tries one count change and then a paired fallback on the original proposal. Use `--without-correction` or `--single-only` to choose the other reported modes. The sampling seed is independent of the training seed.

```sh
uv run --no-sync mattune generate --checkpoint development/checkpoints/model-0.pt \
  --guidance development/checkpoints/guidance.json --target 3 --attempts 64 \
  --output development/candidates.json
```

For the ten validation requests use the [evaluation runner](../experiments/external_comparison/generate_mattune.py), which sets the sampling stream, thread count and block size for each training seed. These requests are distinct from the development grid.

```sh
uv run --no-sync python -m experiments.external_comparison.generate_mattune \
  --checkpoints development/checkpoints/model-0.pt development/checkpoints/model-1.pt development/checkpoints/model-2.pt \
  --guidance development/checkpoints/guidance.json --output development/validation
```
