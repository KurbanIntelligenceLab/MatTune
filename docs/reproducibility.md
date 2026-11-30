# Reproducibility

Use `uv.lock` for the tested dependency versions. Exact chemistry replay uses SMACT 4.0.0. Data split hashes and preprocessing audits are in `results/density_control/materials_inputs.json`. Training/checkpoint metadata and sampling seeds are retained in result records; no API key is needed for verification.

1. Install the package and its crystal extra.
2. Run `mattune verify --results results` to check all evidence hashes, reconstruct summaries and validate projection mathematics.
3. Run the count-correction and external-comparison verification commands in `experiments/README.md`.
4. Run the public tests with `uv run --no-sync pytest`. Build the wheel and source distribution with `uv build` when preparing a release.
5. For new GPU runs, follow the experiment commands with local inputs and fresh output directories.

Configs describe the frozen scientific settings. Density-control and count-correction runners read or validate the matching configs; the other configs serve as protocol summaries, with exact settings in individual records and script arguments. Changing a config does not retroactively change evidence. Saved timing and source hashes retain their original meaning after code refactoring.

Default experiments use three training seeds; external-model streams are explicitly distinguished. Development pools select rules, and confirmation pools evaluate the frozen rules. Verification replays saved data and does not constitute a new experiment.

The release excludes manuscript sources, response letters, PDFs, figures, figure/table scripts and model binaries. They remain local under ignored `development/`. Git ignore rules and package exclusions keep those files out of normal commits and distributions. The MatTune software is released under the [MIT License](../LICENSE).

Verification and tests run manually; this package does not configure an automatic CI workflow.

Historical record names, source identifiers and hashes are preserved as provenance. The `CPT_DATA_DIR` and `CPT_RESULTS_DIR` environment variables remain accepted as fallbacks for existing local workflows; new commands use the `MATTUNE_` names.
