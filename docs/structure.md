# Density retention after structural relaxation

The structural panel uses **unedited development proposals** at 3, 5 and 8 g/cm³. It is separate from the ten validation requests. Within each batch of 64, the first proposal within ±10% of target that passes all three screens and common-state charge balance supplies one slot. Four batches at each request and three replicates give 36 slots per generator. No replacement follows a failed relaxation.

## Replay saved outcomes

Run from the repository root with the crystal dependencies installed.

```sh
uv run --no-sync python -m mattune.structure.verify
```

[The panel](../results/structural_relaxation/slots.json.gz) records all 72 batches in order within each slot. Each batch contains integer compositions and volumes, with nulls for unavailable draws. The selected zero-based index, lattice, placement decisions and relaxed endpoints are stored alongside the batch. For CrystaLLM-π, native coordinates refer to the same selected cell used for both reconstruction methods. Source hashes identify the archived batches. [Provenance](../results/structural_relaxation/provenance.json) identifies the source records, model and original relaxation environment.

Offline replay reselects the proposals, reconstructs maximin placements, checks transfer decisions against saved predicted densities and recalculates volume, density, shortest periodic distance and retention from saved endpoints and generalized forces. It compares all counts by request and replicate with the [numerical summary](../results/structural_relaxation/summary.json).

| Generator | Initial sites | Converged | In band | Retained out of 36 |
|---|---|---:|---:|---:|
| MatTune | Maximin | 34 | 19 | 18 |
| MatTune | Transfer with size check | 34 | 21 | 20 |
| CrystaLLM-π | Maximin | 32 | 26 | 23 |
| CrystaLLM-π | Transfer with size check | 33 | 30 | 27 |
| CrystaLLM-π | Native | 36 | 36 | 36 |

Convergence and density are separate counts. Retention requires both, a finite endpoint and minimum distance ≥ 0.5 Å. The transfer comparison is exploratory. Replicate 0 is counted once. Across replicates 1 and 2, retention increased from 10 to 11 of 24 for MatTune and from 18 to 21 of 24 for CrystaLLM-π. This measures sensitivity to initialization under a learned potential. It does not establish thermodynamic stability.

## Rebuild placements

For maximin placement the largest atom starts at the origin. For each additional atom in descending covalent radius order, choose the best of 512 fractional positions by the minimum periodic separation divided by the sum of the two radii. The PCG64 seed is `[839021, replicate, target]` for block 0. Append the block index for blocks 1 to 3.

Supply the canonical MP-20 training CSV to repeat the donor search, size check and coordinate transfer.

```sh
uv run --no-sync python -m mattune.structure.verify \
  --training-csv "$MATTUNE_DATA_DIR/mp20_train.csv"
```

The nearest compatible training structure must have a different reduced formula. The search considers diagonal repeats and ranks matches by species descriptors and cell strain. Changes to nearest-contact radii predict an isotropic volume adjustment. Accept transfer only if the predicted density is within the requested band. The actual generated lattice remains fixed at initialization. For the 42 rejected transfers, reuse the maximin outcome. Fractional-coordinate hashes use periodic wrapping and rounding to eight decimals.

## Recompute forces or rerun relaxation

The optional structure dependencies supply CHGNet 0.4.2 and its bundled 0.3.0 model. The runner verifies the checkpoint and loaded parameters. The first command below checks terminal generalized forces with the original reference cell. The second simulation command starts BFGS from the initial placements and can take substantially more CPU time.

```sh
uv sync --locked --extra crystal --extra structure
uv run --no-sync python -m experiments.structural_relaxation.run \
  --training-csv "$MATTUNE_DATA_DIR/mp20_train.csv" --forces \
  --output development/structure/forces.json
uv run --no-sync python -m experiments.structural_relaxation.run \
  --training-csv "$MATTUNE_DATA_DIR/mp20_train.csv" \
  --output development/structure/relaxations.json
```

The runner uses two CPU threads, zero external pressure, ASE 3.29.0 FrechetCellFilter and at most 200 BFGS steps for each of 138 starts. A generalized force below 0.05 eV/Å defines convergence. The 72 maximin, 36 native and 30 accepted transfer outcomes supply 180 comparisons after fallback. Use a new output path for each invocation. Different numerical libraries can change trajectories. Inspect endpoint counts and recorded versions before comparing with the archived run. Training-set volume calibration uses the same placement and relaxation functions, as described in the [model instructions](model.md).
