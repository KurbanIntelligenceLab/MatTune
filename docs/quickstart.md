# Quickstart

From the repository root:

```sh
uv sync --locked --no-dev --extra crystal
uv run --no-sync mattune verify --results results
```

Verification uses saved evidence and does not train or sample a model. Install the development dependencies with `uv sync --locked --extra crystal` to run `uv run --no-sync pytest`.

For new GPU generation, supply a locally trained conditioned checkpoint:

```sh
uv run --no-sync mattune generate --checkpoint development/checkpoints/conditioned-0.pt \
  --target 3 --attempts 64 --device cuda --output development/candidates.json
```

For correction of saved proposals:

```sh
uv run --no-sync mattune correct \
  --input results/count_correction/replicate-s0-t3-off.json.gz \
  --target 3 --output development/corrected.json
```

Both commands refuse an existing output file. Add `--ceiling` for a maximum-density request or `--single-only` for the single-count control. Training datasets and model checkpoints are not distributed. See the root README for training commands.
