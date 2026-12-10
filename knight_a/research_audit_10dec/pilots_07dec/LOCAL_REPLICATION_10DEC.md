# Local replication — 10 December 2026

Source: applicant-provided PowerShell console output, Windows; checked-out commit 02848381d368754833ce002349afa076c8f6ddfd. Local filesystem paths omitted. This is a transcription of the reported outputs, not a new assistant-run experiment. Python 3.10.8, NumPy 2.2.6. OPENBLAS_NUM_THREADS=1 for scale pilot; actual BLAS thread count not independently inspected.

## Frozen pack and tests

validate_freeze.py returned without error and printed tag counts S1=2, S3=4, S2=5, S4=5, S6=5, S5=4, and "No learner simulation or held-out evaluation executed." The validator includes SHA-256 checks.

Original Python assessment tests: all five ok; final OK.
- test_budget_replay_and_no_repeat
- test_discriminative_toy
- test_policy_isolation
- test_priors_and_posterior
- test_world_replay_and_split

Node CLI test not executed: node command unavailable. Start-Process for offline demo returned without a reported error; actual local browser interaction not yet confirmed.

## Scale pilot (mean, minimum, maximum across ten seeds)

```text
6 {"particle_ms": [2.96858, 1.2059, 18.498], "particle_KiB": [167.0, 167.0, 167.0], "min_ESS": [83.96184, 38.77918, 126.42447], "mae": [0.01962, 0.00874, 0.03793], "regret_nats": [0.00153, 0.00033, 0.00293], "rank": [1.775, 1.375, 2.125], "exact_ms": [0.98153, 0.9451, 1.0651], "exact_KiB": [20.875, 20.875, 20.875]}
10 {"particle_ms": [1.81934, 1.4724, 2.4098], "particle_KiB": [169.0, 169.0, 169.0], "min_ESS": [150.3007, 37.54659, 214.04774], "mae": [0.02066, 0.01064, 0.02798], "regret_nats": [0.00371, 0.00134, 0.00545], "rank": [1.8875, 1.5, 2.75], "exact_ms": [2.53897, 2.0001, 3.729], "exact_KiB": [338.0, 338.0, 338.0]}
20 {"particle_ms": [1.84699, 1.5915, 2.4701], "particle_KiB": [174.0, 174.0, 174.0], "min_ESS": [174.23303, 9.82054, 286.50151]}
50 {"particle_ms": [3.26465, 2.8492, 4.005], "particle_KiB": [189.0, 189.0, 189.0], "min_ESS": [148.25965, 12.55101, 260.13218]}
```

Numerical results reproduce the recorded pilot; timings differ, as expected. Accuracy against exact inference tested only at K=6/10, on the same particle-selected histories. K=20/50 only demonstrates execution, not diagnostic accuracy; fixed 20 candidates and eight responses, artificial graph extensions. Array memory is not process RSS. Low minimum ESS signals weight degeneracy. No resampling or rejuvenation in this pilot.

## Structure pilot

```text
1 [('E', (0, 11)), ('M', (17, 23)), ('P', (34, 59))]  using  ('P', 'E')
2 [('P', (0, 25)), ('D', (46, 57))]  means computing  ('D', 'P')
topological order ['D', 'P', 'E']
mention adjacency [('E', 'M'), ('M', 'P'), ('P', 'D')] evidence [('D', 'P'), ('P', 'E')]
existing S5-tagged IDs [('13626cee-ed9b-4605-a5d8-c8ade2489bee', 'eigenvalue'), ('796dac23-c09a-4b75-956c-11f5368b5cb4', 'eigenvector'), ('a77a6a89-673c-4eae-a95e-7da494e088fa', 'eigenvector'), ('ddc448d2-a566-48f6-85e6-718c5bf0005f', 'eigenvalue')]
independent P(correct) 0.5335 S4,S5 following correct [0.45    0.74227]
extracted path P(correct) 0.52047 S4,S5 following correct [0.61436 0.72588]
```

Exact numerical reproduction of the reported structure pilot. The path D→P→E is contracted to a candidate S4→S5 relation for an illustrative prior sensitivity comparison. The S4 increase is inferred posterior probability, not learning or proof of a universal prerequisite. Two hand-selected text spans; no independent annotation or extraction precision/recall. No new held-out evaluation executed on this machine.
