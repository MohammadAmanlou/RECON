# KNIGHT-A — 10 December 2026: independent numerical replay and diagnostic audit

Mohammad Amanlou | Interim research evidence for discussion, not a new paper or confirmatory experiment.

## Executive summary

The frozen delivery was not modified. The independent replay reconstructs the numerical Q-matrix, family order, simulator, exact inference and selection procedures at commit `6247d9b9dd9e060d4662c356098b753e77d8982d` using the two published frozen parameter tuples. All nine final Hamming endpoints for three original methods across three regimes and all three published primary Hamming intervals agree at the published precision. Six additional replay tests passed. The original repository test suite, raw original histories and live browser rendering were not re-executed or verified in this environment.

The direct BKT-style comparison gives no clear mismatch Hamming or exact-profile advantage for Hyperedge IG. Brier and ECE favor Hyperedge in mismatch, but censored first exact recovery and average Hamming over the observed assessment budget favor BKT-style. The matched Hamming interval barely excludes zero; all direct contrasts are secondary, unadjusted, and should not be presented as confirmatory. Fixed-parameter diagnostics on the same inspected worlds demonstrate sensitivity to the parameterization, not a causal explanation or independent validation.

## Source and protocol

- Frozen repository: https://github.com/MohammadAmanlou/RECON/tree/6247d9b9dd9e060d4662c356098b753e77d8982d/knight_a
- `assessment.py` and `evaluation.py`: exact 64-state Bayesian inference, binary static mastery, shared question bank and family exclusions, common potential response arrays within each world, independent RNG namespaces.
- `data/protocol.json`: 20 items, 11 families, 8 responses, 30 development worlds (previous fit), 60 held-out worlds (replayed here), 100 simulated learners/world.
- `PHASE3.md`, `results_delivery/summary.csv`, and `results_delivery/contrasts.json`: reference parameter tuples and endpoints. Original raw files were not retrieved; the replay is an independent reconstruction, not byte-for-byte execution of the repository. No new parameter tuning.

## Mathematical model

For mastery vector z in {0,1}^6, factorize the prior over the candidate DAG: p(z)=product_j Bernoulli(z_j; p_j(z_parents)). For roots p_j=r, and for children p_j=sigmoid(b+w*f(z_parents)), with f the mean of parent mastery (additive pairwise) or product (conjunctive hyperedge). Both are soft dependencies; a general pairwise Bayesian network with arbitrary conditional tables can represent conjunction. This is a comparison of specified conditional functions, not a theorem about all pairwise graphs.

The DINA-style response likelihood is P(Y=1|z,q)=1-s if all Q-tagged skills are mastered, otherwise g. Posterior update is p(z|history,y,q) proportional to p(z|history) times the likelihood of y. Marginal mastery estimates are sum_z z_j p(z|history). The threshold 0.5 minimizes posterior expected Hamming loss under equal per-skill misclassification costs; joint MAP would instead minimize exact-profile zero-one loss, and is not the decision rule used here.

IG(q)=H(Y|history,q)-E_z[H(Y|z,q)]. The original BKT-style policy uses the same additive exact posterior and DINA-style likelihood as Pairwise IG, but selects the item with maximum mean marginal variance p_j(1-p_j) over its tags. This is not a dynamic BKT model. Both IG arms already use DINA-like response likelihood; a new baseline must change a documented aspect, not rename an existing arm.

Fitted tuples (r,b,w,slip,guess): pairwise (0.6,-1.5,2.5,0.12,0.25), hyperedge (0.45,-0.8,1.5,0.22,0.25). The previous fitting procedure used fixed random histories on development worlds and equal 32-point grids to minimize final mastery Brier score.

## Pairing and leakage audit

The same simulated learner matrix and item-wise potential responses are reused for every policy in a world. The evaluator alone uses true mastery and supplies responses after each chosen item. Policies receive inferred posterior, bank metadata, eligibility, and RNG; the inspected API does not directly pass the planted graph or true mastery. The candidate graph intentionally matches the generator in matched/noisy and differs in mismatch. This is a code-level inspection, not a formal security proof. The original isolation test addresses four initial policies, not every amended method. The RNG derives policy randomness from the same world seed through a distinct namespace; no adversarial policy is evaluated. Selection uses stable sorted item order but floating-point near-ties can be implementation-sensitive. No learning transitions or empirical human calibration.

## Paired effects

Positive differences favor Hyperedge IG. Twenty independent worlds per regime, 10,000 paired percentile bootstrap resamples (seed 990001), paired standardized effect d_z = mean difference / sample SD of world differences. Exact and ever-exact use Hyperedge minus BKT; lower-is-better metrics use BKT minus Hyperedge. Values below are on their original scale. Runtime is descriptive replay timing only (the reconstruction caches entropy), not the frozen pipeline timing.

### Matched

| Metric | Mean | 95% CI | Paired d_z |
|---|---:|---:|---:|
| hamming | 0.006000 | [0.000083, 0.011750] | 0.443 |
| exact | 0.013000 | [-0.006512, 0.032000] | 0.288 |
| brier | -0.000274 | [-0.002584, 0.001719] | -0.054 |
| ece | -0.023418 | [-0.029280, -0.017445] | -1.679 |
| first_exact | 0.550000 | [0.315500, 0.802013] | 0.953 |
| ever_exact | 0.094000 | [0.064000, 0.123500] | 1.353 |
| runtime | -0.001681 | [-0.003294, 0.000888] | -0.327 |
| mean_error_over_questions_1_to_8 | 0.014958 | [0.003302, 0.026500] | 0.546 |

### Noisy

| Metric | Mean | 95% CI | Paired d_z |
|---|---:|---:|---:|
| hamming | -0.002667 | [-0.009083, 0.003667] | -0.176 |
| exact | -0.002500 | [-0.015500, 0.011000] | -0.079 |
| brier | 0.003382 | [0.000394, 0.006865] | 0.445 |
| ece | 0.017586 | [0.009408, 0.025832] | 0.922 |
| first_exact | 0.069000 | [-0.218500, 0.366012] | 0.101 |
| ever_exact | 0.021500 | [-0.010012, 0.054000] | 0.283 |
| runtime | -0.001244 | [-0.003130, 0.002044] | -0.182 |
| mean_error_over_questions_1_to_8 | -0.007812 | [-0.020677, 0.004990] | -0.262 |

### Mismatch

| Metric | Mean | 95% CI | Paired d_z |
|---|---:|---:|---:|
| hamming | 0.001500 | [-0.004333, 0.006917] | 0.114 |
| exact | -0.014000 | [-0.031500, 0.002000] | -0.350 |
| brier | 0.004320 | [0.001787, 0.006803] | 0.737 |
| ece | 0.020270 | [0.011344, 0.029505] | 0.952 |
| first_exact | -0.283500 | [-0.583000, -0.013475] | -0.423 |
| ever_exact | -0.025000 | [-0.056000, 0.003500] | -0.354 |
| runtime | -0.003109 | [-0.003725, -0.002575] | -2.339 |
| mean_error_over_questions_1_to_8 | -0.024865 | [-0.037125, -0.012875] | -0.885 |

![Paired Hamming effects](paired_hamming.svg)

## Exploratory mismatch diagnostic

The original comparison changes prior form and fitted parameters simultaneously. Holding the full tuple fixed changes only the conditional function, but does not force identical marginal priors; hence this is a parameter sensitivity check, not a complete isolation of structural effects. The original mismatch effect is +0.7917 pp [0.1583, 1.3833]; shared pairwise tuple yields -1.6583 pp [-2.2000, -1.1083]; shared hyperedge tuple yields +0.0583 pp [-0.2417, 0.3583]. This undermines an explanation based on conjunctive structure alone. The generator mismatch also combines parent deletion, additive latent dependence, compensatory response likelihood and learner heterogeneity, so their separate contributions are not identified. A follow-up should freeze a factorial design varying these separately, match prior marginal prevalence where possible, fit on development worlds, and evaluate on new seeds.

![Parameter sensitivity](mismatch_ablation.svg)

## Reproduction

Run in the package folder with Python and NumPy 2.3.5. Output files are provided as the current run. To retain them, copy the folder before rerunning.

```powershell
python -m pip install numpy==2.3.5
$env:OPENBLAS_NUM_THREADS = '1'
python replay_audit.py
python -m unittest test_replay -v
```

To analyze the original raw data once recovered, run `python paired_from_original.py PATH_TO_ORIGINAL_PER_WORLD_JSON --out original_direct_bkt.json`. The script was tested on the reconstructed per-world rows; original file compatibility follows the inspected output schema but has not been tested with the unavailable original raw artifact. Never overwrite the frozen source or re-tune on held-out outcomes.

## Remaining gates

Original `KNIGHT_A_reproducibility_v1_1.zip` (especially `per_world.json`, `fit_manifest.json`, `histories.jsonl`); original repository validation and browser walkthrough; fair distinct multi-skill comparator; fresh confirmatory diagnostics; rerun the documented scale and extraction pilots (source code available in existing Notion tasks, not the frozen GitHub branch). No human-learning, universal hypergraph superiority, admission or funding claim. At the time of the numerical audit, no repository write or email had been made. This branch publishes the audit only.
