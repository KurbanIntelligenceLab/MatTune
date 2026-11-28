# Revision experiments

Install the repository with the `crystal` extra and run commands from its root. Reusable implementation lives in `src/mattune/`; this directory contains experiment runners. Frozen numerical records live in `results/revision/`. No Materials Project API key is required to verify them.

## Saved evidence

| Results subdirectory | Contents |
|---|---|
| `confirmation/` | Three-seed decoding-control records, losslessly compressed JSON |
| `cutoff-development/` | Separate heavy-element cutoff selection |
| `paired-counts/` | Confirmation proposals, count-edit deltas, summaries and calibration records |
| `volume-feedback/` | Development records used by the paired-count experiment |
| `external-generators/` | Raw CrystaLLM-π CIF strings in JSON, parsed records, scores and audit |
| `training/` | Training completion metadata; weights are local inputs |

`results/revision/manifest.json` lists SHA-256 hashes of released JSON artifacts. Records preserve the original timing, checkpoint and source hashes. Archived `files.sha256` and `source.sha256` identify the original experiment source; they do not describe the refactored code. No source archive or model binary is distributed. Optional development records remain available as provenance. Timing values refer to the recorded RTX 5090 runs.

## Verification

```sh
uv run --no-sync mattune verify --results results
python3 experiments/revision/verify_results.py
uv run --no-sync python experiments/revision/verify_code.py
uv run --no-sync python experiments/revision/external-generators/verify.py
```

The standalone results verifier uses only the standard library. It reconstructs all 30 target-by-seed paired comparisons and three ceiling comparisons. Code replay checks saved examples across all three seeds, allowing floating-point rounding differences. The external audit checks the four comparison arms against saved outputs. These commands do not draw new samples. Saved chemistry decisions used SMACT 4.0.0; use that version for exact screen reproduction.

## GPU experiments

Train with `mattune train` as described in the root README. Set `MATTUNE_DATA_DIR` to the MP-20 CSV directory. Keep weights under `development/checkpoints/`, or set `MATTUNE_CHECKPOINT_DIR` to their local directory.

```sh
uv run --no-sync python experiments/revision/evaluate.py confirm \
  --checkpoint development/checkpoints/conditioned-0.pt \
  --arms conditioned --targets 3 --device cuda
uv run --no-sync python experiments/revision/paired-counts/compare.py
```

The evaluator writes fresh JSON records under `results/revision/confirmation/`; supplied compressed records remain unchanged. The historical paired-count runner checks the original checkpoint hashes and RTX 5090 protocol. It expects all three conditioned weights and MP-20 inputs. To direct runner outputs elsewhere, set `MATTUNE_REVISION_RESULTS` and provide the required frozen calibration/development records there. Use `MATTUNE_ROOT` when invoking repository runners from another directory. Rerunning archived streams is a reproduction, not fresh confirmation.

External generation requires the original CrystaLLM-π implementation and released weights; their identifiers are retained in the raw JSON metadata. Keep the inference checkout at `development/CrystaLLM-pi`, weights at `development/checkpoints/pi-weights`, and add the inference checkout to `PYTHONPATH`. Third-party source and weights are not redistributed.
