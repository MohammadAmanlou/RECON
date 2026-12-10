# KNIGHT-A — structure uncertainty and MIRT refinement (v3)

Implemented, executed, and archived synthetic research extension. Original delivery and v2 are preserved. This is not a validated student diagnostic or publication-level novelty claim.

## Quick start

From `knight_a/research_audit_10dec/uncertainty_v3`:

```powershell
python -m pip install -r ../requirements_v2.txt
python session.py verify
python session.py assess --model graph_newton --simulate --out graph_session_01.json
python session.py assess --model mirt_correlated_risk --simulate --out mirt_session_01.json
```

Omit `--simulate` to answer actual items interactively. Manual sessions do not expose a planted profile or error score. `--regime` and `--seed` are illustrative simulator settings, not evaluation controls; use a new output file. `session.py verify --previous` additionally calls the existing v2 CLI with the original validator/tests; that combined clean checkout has not been exercised in the assistant environment. The v3 Python suites and two real-bank CLI sessions were actually run. Bank bytes verified against Git blob `b703fbf1b7280bf6f5b905a1f70219e93de8bbc8`. The existing four-policy HTML browser demo remains unchanged; v3 is a CLI/API addition.

## Joint structural model

Each of S3, S5 and S6 has a two-parent candidate group. For each group we consider both parents, first alone, or second alone, with initial probabilities .5/.25/.25. S4's unary edge is fixed. Cartesian product yields 27 acyclic graphs. Three response/prior families (pairwise DINA, hyperedge DINA, compensatory CDM) have the archived five-parameter tuples; the family prior is initially uniform. Let `c=(G,M)`, and `Z` be one of 64 mastery vectors:

`p(c,z|h) ∝ pi_c p_c(z) product_{(q,y) in h} p_M(y|z,q)`.

The 81 components yield 5,184 joint states. Because responses depend on `(M,Z)` but not directly on `G`, the conditional `p(G|M,Z,h)=p(G|M,Z)` is invariant. Thus storing 192 probabilities for `(M,Z)` suffices for exact response updates; the full component posterior is recovered by marginalizing with this invariant conditional. This is tested against dense enumeration. Acquisition targets binary mastery, not model identity: `H(Y|h,q) - sum_z p(z|h) H(Y|z,h,q)`, marginalizing family before the conditional entropy. Edge inclusion is the posterior mass of graphs containing that edge. These are learner-conditioned model weights, **not estimates of a single course-level true graph**.

For fixed random development histories, let `e_ic = sum_z p_c(z) p(h_i|M,z)`. Fit the mixing weights from observed responses only, using `F(pi) = -sum_i log(sum_c pi_c e_ic) - sum_c alpha_c log(pi_c)`, where `alpha=20*pi_initial` is the Dirichlet pseudo-count vector (Dirichlet parameters `1+alpha`). The MAP objective is strictly convex in the positive simplex since the negative log-likelihood Hessian is positive semidefinite and the prior contributes a strictly positive diagonal `alpha/pi^2`. Hence the constrained stationary point is the unique numerical minimizer for the chosen positive components. This does not imply the true graph is identifiable: similar component likelihoods and the strong candidate restrictions limit interpretation.

### MAP optimization

- Archived EM: 81-component fit reached cap 500; full-only fit met relative objective tolerance in 147 steps. Retained all results.
- Separate Newton protocol: same exact objective, initializer from EM, equality constraint via KKT solve and positive Armijo line search. Graph converged after 3 Newton steps; full-only after 1. Tangent gradient per learner: `3.385e-13` and `7.331e-9` respectively (threshold `1e-8`). Graph objective 16058.031331 → 16058.026868; maximum weight change .005561. Full objective 15989.861239 → 15989.861208; maximum change .000394. The numerical improvement did not alter final Hamming scores on the subsequent fresh replication.

### Structure evidence (first 60 new worlds, 6000-series)

| Method | Matched Hamming | Noisy Hamming | Mismatch Hamming |
|---|---:|---:|---:|
| Pairwise DINA IG | .15417 | .22567 | .21500 |
| Hyperedge DINA IG | .14400 | .21842 | .21083 |
| Compensatory IG | .15825 | .22642 | .19925 |
| Static BKT | .14925 | .22208 | .20358 |
| Graph fixed weights | .14575 | .22133 | .20308 |
| Graph learned EM | .14600 | .22158 | .20342 |
| Full graph learned mixture | .14608 | .22167 | .20417 |

Primary mismatch full minus graph = +0.075 percentage points, paired 95% CI [-0.0667,+0.2333]. Secondary hyperedge minus graph +0.7417 pp [+0.3165,+1.1750], unadjusted. No independent benefit of graph variation established; response-family mixing may explain the relative gain. Compensatory CDM has lowest mismatch point estimate. Graph learned effective component count about 33.67, graph entropy 2.939 nats vs max log(27)=3.296; substantial uncertainty remains.

### Separate Newton replication (60 additional worlds, 7000-series)

| Method | Matched Hamming | Noisy Hamming | Mismatch Hamming |
|---|---:|---:|---:|
| Pairwise DINA IG | .15350 | .21808 | .21908 |
| Hyperedge DINA IG | .14825 | .21708 | .22167 |
| Compensatory IG | .15892 | .22225 | .22100 |
| Static BKT | .15783 | .21450 | .21983 |
| Graph fixed | .15417 | .21675 | .21833 |
| Graph Newton | .15375 | .21592 | .21975 |
| Full-only Newton | .15158 | .21600 | .21942 |

Primary mismatch full minus graph = -0.0333 pp [-0.2167,+0.1500]. Matched secondary -0.2167 pp [-0.4083,-0.0500]; noisy +0.0083 pp [-0.0917,+0.1083]. The first-run graph effect was not replicated as a clear benefit; graph uncertainty is technically implemented, not established to improve accuracy. EM and Newton versions have identical Hamming endpoints in all worlds of this replication. No post-test tuning.

## Improved multidimensional IRT

Retains Q-constrained six-dimensional logistic 2PL with item-specific discrimination/intercepts. Direct L-BFGS-B optimizes penalized marginal log likelihood analytically, rather than a capped alternating EM fit. Use 2048 scrambled Sobol normal integration points (seed 7321), and compare fixed independent vs equicorrelated normal prior (rho=.35, not estimated). Fit on same 3,000 original development profiles' response histories; responses only in item fitting. Learn monotone logistic mastery mapping with development labels and slope regularization; cross-trait nonnegative mapping for correlated model, diagonal for independent. This mapping is supervised and has extra capacity. Acquisition risk uses conditional independence of mastery indicators and response given theta, not observed latent mastery: for each skill, expected post-answer error is `min(P(Z_j=1,Y=1), P(Z_j=0,Y=1)) + min(P(Z_j=1,Y=0), P(Z_j=0,Y=0))`. Average across skills and subtract from current expected marginal Hamming error. Tested against explicit posterior branches. One-step greedy policy, not globally optimal finite-horizon CAT.

Old v2 actual code bounds intercept [-4,4], slopes [.05,4] differ from its protocol text; v3 deliberately matches actual v2 bounds. Copied v2 parameters verified exactly against archived manifest, not refitted. Both v3 fits stopped by optimizer relative function reduction criterion (42 and 31 iterations); projected gradient infinity norms .001046 and .002641, not the stricter `gtol` threshold, so do not claim exact stationarity or global optimum. All 12 mapping fits report success and none hits the upper slope bound, unlike v2. Two independent item parameters hit a bound, correlated none. Objective improved within each quadrature/ prior setup: independent 16182.4191→16175.3861, correlated 16041.4745→16005.2567. Objectives across different numerical integrations are not direct estimates of the same likelihood. Dev-only sensitivity at 4096 independent Sobol nodes: mean absolute probability changes vs 2048 are .001363 independent and .002316 correlated; no retuning. This is not an exhaustive quadrature-error bound.

| MIRT method | Matched Hamming | Noisy Hamming | Mismatch Hamming |
|---|---:|---:|---:|
| Archived v2 latent IG | .24925 | .29667 | .30158 |
| Independent refined + risk | .21867 | .27558 | .27500 |
| Correlated refined + latent IG | .21583 | .26933 | .26492 |
| Correlated refined + risk | .19292 | .24658 | .24600 |

Primary mismatch v2 minus correlated refined/risk = +5.5583 pp [+4.4748,+6.6583]. Secondary within-refined acquisition effect +1.8917 pp [+1.5167,+2.2583]; no multiplicity correction. Refined MIRT remains worse than CDMs on these synthetic worlds. The total pipeline improvement combines integration, fitting, prior, mapping and acquisition, and does not isolate a causal contribution of each. The correlated model's fixed prior and cross-trait mapping were specified before evaluation. No general claim about MIRT.

## Reproduction and safeguards

```powershell
python refine.py fit --out runs/v3_01
python refine.py fresh --out runs/v3_01
python newton.py fit --out runs/newton_01
python newton.py fresh --out runs/newton_01
```

The Newton run initializes from the archived v3 fit, not a new local run. New directories only. Reusing these fixed seeds reproduces the reported evaluation, not another independent confirmation. Protocol committed at `dfb7f626`, fit at `f02bf080`, Newton protocol at `ae207ad8`, Newton fit at `0b875e2d`. Original 30 development worlds, first fresh 60 worlds/11 arms (660 rows), second fresh 60 worlds/9 arms (540 rows), 100 simulated learners per world. Original 6000-series test smoke initially used seed 6000 with five learners to check repeatability/no-repeat only; no accuracy calculated or fitting influenced; final unit suite uses development seed 100. Full first-run performance data not inspected before fit freeze. Local protocol transcription differed by one trailing space and was restored to Git blob bytes before evaluation; only manifest metadata changed. All previous reported results preserved. Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, single OpenBLAS thread requested. 13 new Python tests; actual CLI graph and MIRT runs on original bank. No human data, independent annotation, or local Windows v3 verification. Structural uncertainty is over a restricted candidate set, not graph discovery from raw educational content; likelihoods are fixed family-level parameters, mixture weights estimated only from synthetic responses. Original browser HTML is not a v3 frontend. No email or admission claims.

References: Bock & Aitkin (1981), *Marginal maximum likelihood estimation of item parameters: Application of an EM algorithm*, https://doi.org/10.1007/BF02293801. Hinne et al. (2020), *A conceptual introduction to Bayesian model averaging*, https://doi.org/10.1177/2515245919898657. These are methodological precedents, not novelty claims.
