# Experiments

Use the [reproducibility guide](../docs/reproducibility.md) for installation, data retrieval and the complete command sequence. All commands below assume the repository root. Run `uv run --no-sync mattune verify --results results` to replay the saved evidence without weights.

| Question | Entry point | Evidence |
|---|---|---|
| Which MP-20 rows and tokens enter training? | [Input audit](density_control/inputs.py) | [Split hashes and preprocessing](../results/density_control/materials_inputs.json) |
| How are the model and guidance fitted? | [Training](../src/mattune/train/conditioned.py), [volume calibration](density_control/calibrate.py), [fitting](density_control/fit.py) | [Calibration outcomes](../results/density_control/calibration.json) |
| Which guidance setting passes the development criteria? | [Selection](density_control/selection.py) | [Scores by setting and seed](../results/density_control/selection.json) |
| How does the remaining mass affect the next choice? | [Mass budget example](density_control/mass_budget.py) | [Seed 0 at 2.25 g/cm³](../results/external_comparison/mattune/s0-t2.25.json.gz) |
| How many screened formulas does each generator supply? | [MatTune](external_comparison/generate_mattune.py), [CrystaLLM-π](external_comparison/generate_pi.py), [joint scoring](external_comparison/score.py) | [Validation](../results/external_comparison/comparison.json) |
| What additional work does count correction require? | [Search replay](count_correction/verify.py) | [Workload](../results/count_correction/workload.json) |
| How often does density survive relaxation? | [Placement and CHGNet](structural_relaxation/run.py) | [Retention](../results/structural_relaxation/summary.json) |

## Mass budget example

With the [fitted guidance and a trained checkpoint](../docs/model.md), inspect the second proposal from seed 0 at 2.25 g/cm³.

```sh
uv run --no-sync python -m experiments.density_control.mass_budget \
  --checkpoint development/checkpoints/model-0.pt --guidance development/checkpoints/guidance.json
```

The sampled volume of 139.85 Å³ gives a target mass of 189.50 u. Four chlorine atoms leave 47.70 u. The joint charge, mass and volume scores for Ti × 1, Mg × 2, V × 1 and stop are 0.866, 0.345, 0.082 and 0.000. These scores contribute to logits. The sampled titanium atom brings the remaining mass to −0.17 u.
