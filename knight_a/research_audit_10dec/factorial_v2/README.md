# Controlled model-mismatch factorial

This version addresses the original mismatch confounding by explicitly switching four generator mechanisms. It does not reproduce the original mismatch generator. Twelve independent seeds, all 16 cells, 50 learners per cell/seed, four pipelines; 9,600 simulated cell-learner profiles (paired across cells, not 9,600 independent units), 768 world-cell-method records. Five tests passed. No tuning. Same base random variates and item endpoints across all cells; separate original fitted-pipeline and shared-parameter comparisons.

## Run

```bash
python -m unittest -v test_factorial
# Linux: OPENBLAS_NUM_THREADS=1 python factorial.py --out new_run
# PowerShell: $env:OPENBLAS_NUM_THREADS='1'; python factorial.py --out new_run
```

All files are in `results`; a new directory is required. `manifest.json` hashes code, protocol and dependencies. Batched numerical ties may differ from the original scalar policy; all arms use the same batched implementation.

## Results

Main effects on shared-parameter Pairwise-minus-Hyperedge Hamming contrast (percentage points, positive increases relative Hyperedge advantage):

| Switch | Mean | Paired seed-bootstrap 95% interval |
|---|---:|---:|
| Edge deletion | -0.0382 | [-0.2049, 0.1076] |
| Additive latent dependencies | -0.5451 | [-1.0694, -0.0903] |
| Compensatory responses | +0.3021 | [-0.1354, +0.7326] |
| Learner heterogeneity | -0.5174 | [-1.1562, +0.1736] |

When all switches are on: Hyperedge Hamming .25333, Pairwise at shared tuple .24222, Compensatory at shared tuple .24250, separately fitted Pairwise .26167. The shared-parameter contrast is -1.111 pp [-1.917,-0.278], whereas the separately fitted contrast is +0.833 pp [-0.250,+1.889]. Thus the direction is sensitive to calibration choices. The additive latent main effect is consistent with the inductive-bias mismatch hypothesis but the intervals are exploratory and unadjusted. No universal superiority or causal claims about real learners. Changing heterogeneity also affects compensatory responses by design; interaction effects and every cell are supplied. A larger independent confirmatory study should prespecify a narrower contrast, calibrate on independent development data, and eventually use human response data.
