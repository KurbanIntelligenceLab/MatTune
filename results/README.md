# Experiment results

This directory contains numerical records grouped by experiment. The descriptions below identify what each file or filename pattern contains. Paths are relative to `results/`.

[index.json](index.json) connects experiments to configurations, entry points and result files. [manifest.json](manifest.json) inventories all released JSON/JSON.gz artifacts with SHA-256 checksums. Compressed files are ordinary gzip-compressed JSON.

## Density control

| File or pattern | Experiment or contents |
|---|---|
| `density_control/confirmation/seed-*/conditioned-*.json.gz` | Fresh density-conditioned generation at each requested density |
| `density_control/confirmation/seed-*/guided-*.json.gz` | Generation with local KL density steering |
| `density_control/confirmation/seed-*/unguided-*.json.gz` | Matched generation with density steering disabled |
| `density_control/confirmation/seed-*/cutoff-*.json.gz` | Heavy-element masking control |
| `density_control/cutoff_development/*.json` | Separate selection of the element-mass cutoff and its recorded decision |
| `density_control/zero_shot_retargeting.json`, `retarget_t10_s*.json` | Reusing trained models across requested densities |
| `density_control/steering_frontier_rows.json` | Individual settings from target-specific training and deployment sweeps |
| `density_control/conditional_baseline.json` | Aggregated projected and conditional model comparison |
| `density_control/generated_plausibility.json` | Decoding and composition/cell screening outcomes |
| `density_control/projection_example.json` | Numerical example of a local mass-moment projection |
| `density_control/materials_inputs.json` | Input split hashes, preprocessing and model/tokenizer audit |
| `density_control/plausibility_reference.json` | Reference statistics for composition/cell plausibility screening |
| `density_control/training/*.json` | Training completion and checkpoint metadata; weights are local inputs |

## Count correction

| File or pattern | Experiment or contents |
|---|---|
| `count_correction/replicate-s*-t*-off.json.gz` | Conditioned proposal pools used for the paired correction comparison |
| `count_correction/replicate-s*-t*-lookup.json.gz` | Volume-lookup decoding control at the evaluated target |
| `count_correction/*-changes.json.gz` | Indexed single-count, paired-count and, where applicable, ceiling edits with associated metrics |
| `count_correction/seed-*.json` | Per-seed comparison summaries across targets and decoding arms |
| `count_correction/complete.json` | Combined summaries for the three independently trained seeds |
| `count_correction/development.json`, `pilot-*-changes.json.gz` | Correction outcomes on separate development pools |
| `count_correction/development_pools/` | Saved proposal pools and calibration checks for volume-feedback development |
| `count_correction/lookup.json` | Frozen volume-dependent atom-count lookup |
| `count_correction/common-states-table.json` | Element-to-oxidation-state mapping for the chemistry sensitivity analysis |
| `count_correction/plausibility_reference.json` | Frozen reference used by the correction screens |
| `count_correction/checkpoint_hashes.json` | Identifiers of the conditioned models used for generation |

Apply single-count deltas to the raw pool before paired-count deltas. Ceiling edits form a separate sequence beginning with the raw pool. Each edit record identifies its source pool by checksum. Development pools and confirmation pools serve different scientific roles.

## Candidate selection

| File | Experiment or contents |
|---|---|
| `candidate_selection/best_of_n.json` | Density accuracy and formula variety from unguided candidate selection at different budgets |
| `candidate_selection/hybrid_selection.json` | Candidate selection after local density steering |
| `candidate_selection/smc_tuned.json` | Particle-selection width and target sweep |
| `candidate_selection/smc_diversity.json` | Accuracy and formula variety for particle-based selection |
| `candidate_selection/summary.json` | Combined numerical aggregation, also including density-control and finite-sequence experiments |

## Finite sequences

| File or pattern | Experiment or contents |
|---|---|
| `finite_sequence/synthetic_ground_truth.json` | Exact distributions for the enumerated sequence task |
| `finite_sequence/train_mask_only_seed*.json` | Training and evaluation with support masking |
| `finite_sequence/train_projected_seed*.json` | Training and evaluation with local moment projection |
| `finite_sequence/tilt_comparator.json` | Sequence-level KL-tilt comparator |
| `finite_sequence/induced_vs_tilt.json` | Local-projection and sequence-level distribution comparison, including prefix diagnostics |
| `finite_sequence/steering_frontier.json` | Exact target sweep for additive charge control |

## External comparison

| File or pattern | Experiment or contents |
|---|---|
| `external_comparison/raw/s*-t*.json.gz` | Raw CrystaLLM-π CIF strings and generation settings for each sampling stream and density target |
| `external_comparison/smoke/*.json.gz` | Separate inference smoke-check outputs |
| `external_comparison/parsed.json.gz` | Compositions and cells recovered independently from atomic sites and CIF headers |
| `external_comparison/scores.json` | Matched-budget screening and distinct-formula outcomes for the compared workflows |
| `external_comparison/audit.json` | Independent consistency checks on the saved comparison records |

## Metrics and verification

The shortlist metric counts distinct reduced formulas passing the density, charge-balance, electronegativity and packing screens within each nonoverlapping batch of 64 proposals. Best-of-16 density error is the smallest absolute error among decoded proposals per batch of 16, in g/cm³. Empty-group counts and denominators are retained in source records. A ceiling accepts densities at or below the bound; a point-target band accepts ±10% around the requested value.

Records containing `config_hash` and `payload_sha256` additionally validate their configuration and payload. Proposal pools retain one row per attempt, including decoding failures. Historical source names and hashes remain provenance identifiers; they are not current command paths.

```sh
uv run --no-sync mattune verify --results results
```

Run this command from the repository root. It checks the inventory and reconstructs numerical summaries without drawing new samples. See the [experiment instructions](../experiments/README.md) for the additional correction replay and external audit commands.
