# KNIGHT-A Research Workbench — integrated research release

One local dashboard for the original adaptive assessment, V2 scalable inference and V3 structure uncertainty / refined MIRT. It calls the published Python engines directly; the JavaScript is presentation and local request handling only. No external API, account, GPU or Node installation is needed. The original delivery and all existing experiment artifacts remain unchanged.

## Quick start (repository root)

```powershell
python -m pip install -r knight_a/research_audit_10dec/requirements_v2.txt
python run_knight.py
```

The local server listens on `127.0.0.1:8765`; a browser opens automatically. If that port is in use, run `python run_knight.py --port 8766`. Use `--no-browser` to open the displayed address manually. Stop with Ctrl+C. Run the server only on a trusted local machine: it is not a public deployment or authenticated service. Manual assessment history is held in the browser and transmitted to the local process for replay; it is not persisted on the server. Export explicitly to save a JSON trace.

## Five-minute meeting walkthrough

1. Assessment: select **Graph uncertainty · Newton MAP**, synthetic mode, mismatch, seed 17; start, observe one answer, explain the posterior skill and edge probabilities, then run remaining questions. Click a model's name to choose another policy and start/reset. Switch to manual mode to answer the original items yourself. No hidden truth is reported for manual assessment.
2. Compare: run all 14 modes on one synthetic learner using the same potential responses. This illustrates the selection process; it is not a statistical ranking or independent performance test.
3. Evidence: choose a specific archived evaluation and regime. Review Hamming, exact profile, Brier and ECE; paired intervals are drawn from archived summaries. The five evaluations retain their own seeds and are not pooled. Direct BKT intervals for original delivery come from the independent replay. The controlled factorial is exploratory. V3 MIRT improved versus V2 but remains worse than CDMs; an independent benefit from graph variation has not been established.
4. Scalability: run K=100, then inspect the archived numerical comparisons. Exact reference exists only through K=14; a large-K run does not establish accuracy on students or universal scaling. Persistent array size is not peak RSS.
5. Structure extraction: extract a passage or the archived examples; inspect provenance and typed candidate relations. A person must explicitly approve directional candidates and enter a justification before compiling. No review is prefilled. The compiled concept graph can be exported; it does not overwrite the original frozen graph or Q matrix. To run a custom assessment, provide a separately specified compatible bank and explicit model parameters to the [V2 CLI](../RELEASE_V2.md).

## Live modes

Eight V3 modes are delegated directly to `uncertainty_v3/session.py`: graph Newton, full Newton, graph EM, fixed graph, correlated MIRT risk, correlated MIRT latent IG, independent MIRT risk, and archived MIRT V2 latent IG. Six additional modes adapt `scalable_v2/engine.py`: pairwise DINA exact, hyperedge DINA exact, compensatory exact, static BKT-style tagged variance, hyperedge IS and hyperedge resample-move. The latter four exact/particle modes use the corresponding archived development fits. BKT-style is static, not full dynamic BKT. Stateless replay reconstructs the session from the configuration and observed options/steps; no learner truth enters a policy. Synthetic truth is displayed only as a demonstration aid.

## Verify the actual checkout

From the repository root:

```powershell
python run_knight.py --verify
```

This runs V3 lineage checks, earlier integrated/original suites and the eight new acceptance tests. It includes a 14-mode complete simulation, 64 V3 direct API steps, manual no-oracle/replay checks, K=6/100 benchmark, review gate, evidence schema and HTTP origin/host checks. The portable verifier normalizes only OS-specific path keys from the two V3 computed manifests; all byte-level SHA-256 values are still checked unchanged. Git attributes preserve frozen KNIGHT-A bytes across platforms. No fitting or held-out evaluation is rerun. Unit checks use illustrative seeds rather than selecting new test-set results. For optional real-browser checks:

```powershell
python -m pip install playwright
python -m playwright install chromium
python knight_a/research_audit_10dec/workbench/browser_test.py --screenshots workbench-screens
```

Default browser tests use the real published engines, direct localhost navigation and genuine HTTP. `--fixture` deliberately replaces the research backend with labelled test-only data; `--bridge` is a test-only adapter for restricted browser environments that cannot navigate to localhost. Neither flag is used by the normal launcher. This turn's local Chromium fixture/HTTP bridge test passed; direct localhost navigation is blocked in the assistant sandbox and the full repository cannot be cloned there. See `browser_fixture_log.txt`. The fixture test is not a claim that the real 14-mode checkout test has run. The included CI workflow is intended to run the real-engine acceptance and browser tests on a fresh checkout; inspect the actual run status before claiming it passed.

## Evidence and fallback

- [V3 results and theory](../uncertainty_v3/README.md)
- [V2 workflow and archived experiments](../RELEASE_V2.md)
- [Original independent replay](../INTERIM_EVIDENCE_REPORT.md)
- [Prior standalone four-model offline HTML](../demo_v2/demo.html) (download/open directly without Python if the local server fails)
- [Frozen original delivery](https://github.com/MohammadAmanlou/RECON/tree/6247d9b9dd9e060d4662c356098b753e77d8982d)

Research boundary: all benchmark learner responses are synthetic; Q-tags and prerequisites are curator hypotheses. Graph weights are learner-conditioned candidate weights, not identified course graphs. No independent structure annotations or student-response validation. This is a reproducible research prototype, not a deployed validated educational product.
