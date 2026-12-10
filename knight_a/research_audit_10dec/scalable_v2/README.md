# Scalable posterior engine v2

A configurable static learner model, exact reference and bounded importance-weighted particles, with adaptive systematic resampling and two Gibbs sweeps targeting the posterior given **all** observed responses. The Gibbs update evaluates the local Markov blanket (own CPD, child CPDs and observed item likelihoods containing that skill); `test_conditional` checks it against the full log posterior. IS and RM begin with identical particles within a history, independent of generator randomness, to reduce comparison noise. No hidden truth is accepted by the assessment class.

## Run (from this directory)

```bash
python -m pip install -r ../requirements.txt
python -m unittest -v test_engine
# Linux: OPENBLAS_NUM_THREADS=1 python benchmark.py --out new_run
# PowerShell: $env:OPENBLAS_NUM_THREADS='1'; python benchmark.py --out new_run
```

A fresh output directory is required. `results/manifest.json` hashes the actual source and protocol, `per_history.json` includes all 150 rows, `summary.csv`/`.json` aggregate ten histories per size. Tests: 7/7 passed, including exact parity to the original numerical replay, Markov blanket log-odds, deterministic replay, normalization, family/budget exclusions, likelihood endpoints, resampling, validation.

## Results

| K | IS mean posterior MAE | RM mean posterior MAE | IS mean IG regret (nats) | RM mean IG regret |
|---:|---:|---:|---:|---:|
| 6 | .01831 | .01684 | .000470 | .000314 |
| 10 | .02488 | .01790 | .000877 | .000223 |
| 14 | .02560 | .01967 | .001064 | .000387 |

| K | IS mean minimum pre-move ESS | RM mean minimum pre-move ESS | IS ms | RM ms | particle array KiB |
|---:|---:|---:|---:|---:|---:|
| 6 | 115.25 | 216.16 | 1.00 | 3.87 | 167 |
| 10 | 116.57 | 205.35 | 1.10 | 5.80 | 169 |
| 14 | 123.84 | 220.54 | 1.79 | 8.17 | 235 |
| 20 | 113.58 | 222.38 | 1.41 | 10.93 | 334 |
| 50 | 103.49 | 213.84 | 2.64 | 31.54 | 829 |
| 100 | 122.26 | 220.50 | 5.66 | 54.81 | 1654 |

Exact K=14 took 29.58 ms with 7520 KiB persistent arrays. Times are local measurement, not guaranteed performance. MAE averages prior and eight posterior snapshots; acquisition regret measures the approximate recommendation against the exact best available score under common random histories, not performance of a closed-loop adaptive policy. Larger bank has 2K synthetic items with every skill represented. Eight observations do not identify all skills; at K=100 RM Hamming .398 versus IS .391 and Brier .23955 versus .23893, no improvement in those descriptive truth metrics. The RM minimum ESS is measured before moves, not after reset; after-resample ESS does not prove particle diversity. Unique fractions can decrease relative to IS. No exact reference above K=14, no human data, ten matched-model histories per size only, no inferential superiority claim. Array memory excludes temporaries and Python overhead. This is a new bounded engineering benchmark, not an overwrite of the original pilot.
