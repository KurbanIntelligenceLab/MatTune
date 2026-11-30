# Experiments

Run commands from the repository root after installing MatTune. Experiment and result folders use the same scientific categories. The [results guide](../results/README.md) explains individual JSON records and filename patterns. Shared algorithms live in `src/mattune/`; these scripts orchestrate experiments and record numerical outputs.

| Question | Entry points | Evidence |
|---|---|---|
| Density control and conditioning | `density_control/evaluate.py`; `mattune train` | `results/density_control/` |
| Single-count and paired correction | `count_correction/compare.py`; `mattune correct` | `results/count_correction/` |
| Candidate selection under a proposal budget | `candidate_selection/best_of_n.py`, `hybrid_selection.py`, `run_shortlists.py` | `results/candidate_selection/` |
| Exact finite-sequence distributions and comparator | `finite_sequence/compute_ground_truth.py`, `steering_frontier.py`, `train_comparator.py` | `results/finite_sequence/` |
| External generator comparison | `external_comparison/generate_pi.py`, `parse_pi.py`, `score.py`, `verify.py` | `results/external_comparison/` |

Settings are described by the corresponding JSON file in `configs/`. Exact per-run settings, seeds, checkpoint hashes and original code identifiers remain inside the evidence records. The density-control config retains the frozen protocol hash referenced by saved records; the readable protocol heading has been updated for this release. Development and confirmation pools serve different scientific roles and must not be pooled indiscriminately.

## Verify existing evidence

```sh
uv run --no-sync mattune verify --results results
uv run --no-sync python experiments/count_correction/verify.py
uv run --no-sync python experiments/external_comparison/verify.py
```

## Run new experiments

Keep raw inputs and weights local. Set `MATTUNE_DATA_DIR` to the directory containing `mp20_train.csv` and `mp20_val.csv`, and `MATTUNE_CHECKPOINT_DIR` to the conditioned checkpoint directory. Density experiments use three training seeds, 0, 1 and 2. External generation uses three sampling streams from one released model; it is not three independently trained external models.

```sh
uv run --no-sync python experiments/density_control/evaluate.py confirm \
  --checkpoint development/checkpoints/conditioned-0.pt \
  --arms conditioned --targets 3 --device cuda \
  --output-dir development/runs/density-seed0

uv run --no-sync python experiments/count_correction/compare.py \
  --output-dir development/runs/count-correction

uv run --no-sync python experiments/candidate_selection/best_of_n.py \
  --ckpt development/checkpoints/projected_d5.0.pt \
  --output-dir development/runs/selection

uv run --no-sync python experiments/finite_sequence/compute_ground_truth.py \
  --output-dir development/runs/exact-distribution
```

Use a new output directory for each invocation. Runners refuse to write into released results. `run_shortlists.py` instead accepts a new JSON file via its existing `--out` argument. For another working directory, set `MATTUNE_ROOT` to this checkout. Override read-only evidence inputs with `MATTUNE_RESULTS_DIR`.

The count-correction runner checks the recorded conditioned checkpoint hashes, frozen streams and SMACT 4.0.0. CUDA is required for its inference, but a specific GPU model is not required. Timing comparisons in the saved evidence were measured on an RTX 5090 and should not be interpreted as timings on another device. Reusing the archived streams reproduces existing experiments; fresh confirmation requires a separately defined protocol.

External generation requires the original CrystaLLM-π source at `development/CrystaLLM-pi` and weights at `development/checkpoints/pi-weights`. Add the inference checkout to `PYTHONPATH`; its model identifiers are preserved in raw JSON metadata. Generation, parsing and scoring accept `--output-dir`. Parsing and scoring read from `MATTUNE_RESULTS_DIR/external_comparison/`; organize newly generated inputs there in a separate local evidence tree before running the next stage. Third-party source and model weights are not redistributed.
