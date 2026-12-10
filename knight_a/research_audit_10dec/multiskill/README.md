# Fresh-world multi-skill comparator — results

Protocol was committed before fresh evaluation (c070a24). This experiment uses the independent numerical replay, not an execution of the original frozen repository. Four unit checks passed and both original DINA fits were recovered exactly. The new comparator is a restricted binary-profile compensatory logistic CDM, not full MIRT or unrestricted G-DINA.

## Reproduce

From this directory, with NumPy 2.3.5:
```bash
python -m unittest test_compare -v
python compare.py tune --out new_run
python compare.py fresh --out new_run
```
Use a fresh output directory. Original fit and protocol hashes are checked before evaluation. No retuning on fresh worlds.

## Results

30 development worlds and 60 fresh evaluation worlds (100 learners/world); 240 world-method records, 8 items per learner, no repeated item families. Same 32-point grid, common Brier tuning objective, exact posterior, shared potential answers and paired world-level bootstrap (10,000 replicates).

| Model | Fitted (r,b,w,slip,guess) | Dev Brier |
|---|---|---:|
| pairwise_dina | [0.6, -1.5, 2.5, 0.12, 0.25] | 0.151922 |
| hyperedge_dina | [0.45, -0.8, 1.5, 0.22, 0.25] | 0.151186 |
| pairwise_compensatory | [0.45, -1.5, 2.5, 0.22, 0.25] | 0.153889 |

| Regime | Method | Hamming@8 | Exact@8 | Brier | ECE | Censored first exact |
|---|---|---:|---:|---:|---:|---:|
| matched | pairwise_ig | 0.150417 | 0.4165 | 0.112407 | 0.043547 | 5.8785 |
| matched | hyperedge_ig | 0.151500 | 0.4140 | 0.115074 | 0.064018 | 5.8575 |
| matched | pairwise_compensatory_ig | 0.158833 | 0.3800 | 0.120442 | 0.056827 | 5.5330 |
| matched | pairwise_static_bkt | 0.154417 | 0.4065 | 0.115481 | 0.046776 | 5.8395 |
| noisy | pairwise_ig | 0.222917 | 0.2640 | 0.160902 | 0.075271 | 6.3595 |
| noisy | hyperedge_ig | 0.225500 | 0.2530 | 0.159421 | 0.058039 | 6.6200 |
| noisy | pairwise_compensatory_ig | 0.227417 | 0.2430 | 0.161420 | 0.053470 | 6.2920 |
| noisy | pairwise_static_bkt | 0.224417 | 0.2610 | 0.164089 | 0.080576 | 6.5150 |
| mismatch | pairwise_ig | 0.218000 | 0.2710 | 0.163761 | 0.086815 | 6.6260 |
| mismatch | hyperedge_ig | 0.214417 | 0.2530 | 0.156691 | 0.057349 | 6.7555 |
| mismatch | pairwise_compensatory_ig | 0.212833 | 0.2700 | 0.154402 | 0.059705 | 6.4920 |
| mismatch | pairwise_static_bkt | 0.213083 | 0.2815 | 0.159611 | 0.079300 | 6.6135 |

Primary contrast, mismatch compensatory IG minus hyperedge IG Hamming: −0.15833 percentage points, 95% paired CI [−0.575, +0.28333]. Not resolved. Pairwise-DINA minus hyperedge mismatch contrast +0.35833 pp [−0.13333, +0.825], so the old positive interval does not replicate on fresh seeds. BKT minus hyperedge mismatch −0.13333 pp [−0.64167, +0.38333]. Matched compensatory minus hyperedge +0.73333 pp [+0.275, +1.19167], secondary descriptive result. No uniform advantage. The point estimate for compensatory is lowest in mismatch but this is not evidence of superiority over all comparators.

The fresh seeds are independent draws from the same synthetic generator family, not external student data. The generator mismatch is still jointly altered (graph, prerequisite response function, compensatory response and learner ability). This compares calibrated pipelines, not a causal isolation of structure. No item-specific calibration or real-world validity is established. Secondary intervals are unadjusted. No further tuning is warranted on these worlds.

See results/summary.json for all paired contrasts, results/per_world.json for raw world summaries and results/fit_manifest.json for all grid scores.
