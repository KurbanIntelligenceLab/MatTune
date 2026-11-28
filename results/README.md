# Numerical evidence

`index.json` maps each scientific question to configuration and result files. `manifest.json` inventories every released JSON/JSON.gz artifact with its SHA-256 checksum. Verification rejects missing, extra or modified evidence files. JSON contents were preserved when organizing the release; historical module names and source hashes are provenance, not current execution paths.

| Folder | Scientific content |
|---|---|
| `density_control/` | Conditioning, KL steering, input audits, calibration and training metadata |
| `count_correction/` | Proposal pools, single/paired edit deltas, ceiling results and development controls |
| `candidate_selection/` | Best-of-n, hybrid selection, particle comparisons and combined numerical summary |
| `finite_sequence/` | Exact distributions, trained projection results and sequence-level comparator |
| `external_comparison/` | Raw CIF strings inside JSON, parsed candidates, comparison scores and independent audit |

Records with `schema_version`, `config_hash` and `payload_sha256` additionally validate their configuration and payload independently. Proposal pools contain one row per attempt, including decoding failures. Edit records store indexed replacements and the SHA-256 of their source pool. Apply single-count deltas before paired-count deltas. Ceiling edits are a separate sequence beginning with the raw pool. Compressed files are ordinary gzip-compressed JSON.

The primary shortlist metric counts distinct reduced formulas passing the density, charge-balance, electronegativity and packing screens within each nonoverlapping batch of 64 proposals. Best-of-16 density error is the smallest absolute error among decoded proposals per batch of 16, reported in g/cm³. Empty-group counts and denominators are retained in source records. A ceiling accepts densities at or below the bound; a point-target band accepts ±10% around the requested value.

The combined `candidate_selection/summary.json` also contains density-control and finite-sequence summaries. Cross-category inputs are resolved through the manifest. Checkpoint manifests describe local model files; model weights are not distributed.
