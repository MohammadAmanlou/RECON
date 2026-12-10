# KNIGHT-A — Bayesian adaptive assessment

**Integrated research workbench** · Direction A · Mohammad Amanlou

An executable, local research prototype for learner-profile-aware adaptive assessment under a fixed question budget. This branch preserves the frozen original experiment and adds a six-dimensional MIRT comparison, Bayesian model/graph uncertainty, scalable posterior inference, and review-gated text extraction.

## Run the dashboard

Python 3.10+; use a clean checkout of `knight-a-10dec-research-audit`:

```powershell
git clone --branch knight-a-10dec-research-audit https://github.com/MohammadAmanlou/RECON.git
cd RECON
python -m pip install -r knight_a/research_audit_10dec/requirements_v2.txt
python run_knight.py
```

The browser opens the local workbench at `http://127.0.0.1:8765/`. No external API, account, GPU or Node required. Ctrl+C stops it. If needed, use `--port 8766` or `--no-browser`.

[**Workbench guide and meeting walkthrough**](knight_a/research_audit_10dec/workbench/README.md) · [Verification instructions](knight_a/research_audit_10dec/workbench/README.md#verify-the-actual-checkout) · [Offline fallback HTML](knight_a/research_audit_10dec/demo_v2/demo.html)

## Workbench preview

The screenshots below are from an actual Ubuntu CI browser run at `1104b573`, using the real Python engines and archived results (resized for documentation). The subsequent portability fix did not change the UI.

![Research Workbench assessment, real synthetic session](docs/workbench/assessment.png)

[View the archived research-evidence screen](docs/workbench/evidence.png).

## Release acceptance

**Passed on both Windows and Ubuntu, Python 3.10**, at code commit [807a4ef](https://github.com/MohammadAmanlou/RECON/commit/807a4ef57c13b60584f97c980ac08a6af529bc93): 66 Python tests, 85 hash/fit-lineage checks, all 14 live modes on the same simulated learner, 64 V3 direct-API parity steps, manual no-oracle/replay checks, K=6/100 numerical benchmark, review gate, actual Chromium localhost browser flows, three JSON exports and mobile layout. No browser page errors or external requests. [CI run and screenshots](https://github.com/MohammadAmanlou/RECON/actions/runs/48649706166). Initial Windows verification failed on path-key portability; corrected by normalizing keys without weakening byte-level SHA-256 checks and adding Git attributes for exact frozen bytes. The local fixture test is supplementary, not the basis for release acceptance. Applicant's personal computer still needs its own quick launch check.

## What's inside

| Module | What is implemented / evaluated |
|---|---|
| [Adaptive assessment](knight_a/research_audit_10dec/workbench/) | 14 live modes using published Python engines; manual and synthetic modes, posterior trajectories, question scores, JSON trace |
| [Graph uncertainty & refined MIRT](knight_a/research_audit_10dec/uncertainty_v3/README.md) | 27 candidate DAGs, 81 components, exact compressed inference, Newton MAP, Sobol MIRT, Hamming-risk acquisition; two 60-world evaluations |
| [Scalable inference](knight_a/research_audit_10dec/scalable_v2/README.md) | Exact, importance sampling, adaptive resampling + Gibbs through K=100; exact-reference quality through K=14 |
| [Controlled mismatch study](knight_a/research_audit_10dec/factorial_v2/README.md) | 16 generator cells, 12 seeds, 768 records |
| [Structure extraction](knight_a/research_audit_10dec/extraction_v2/README.md) | Source offsets, typed candidate relations, explicit approval and cycle-checked graph compilation |
| [Original audit](knight_a/research_audit_10dec/INTERIM_EVIDENCE_REPORT.md) | Independent numerical replay, direct paired BKT comparison and parameter sensitivity |
| [Earlier workflow](knight_a/research_audit_10dec/RELEASE_V2.md) | Versioned CLI, tests, manifests, raw records and reproducible commands |

## Scientific result in brief

The refined MIRT pipeline reduces mismatch Hamming error from 30.16% to 24.60% on paired fresh synthetic worlds (5.56 percentage points, 95% CI 4.47–6.66). CDMs remain stronger on these settings. The graph mixture is fully implemented and its simplex MAP solver converged; the incremental benefit of varying candidate graphs versus the full-graph-only mixture is not established by either fresh evaluation. Results remain synthetic, not evidence of human learning or universal hypergraph superiority. No independent annotation of prerequisites or empirical student-response calibration has been completed.

## Verify

```powershell
python run_knight.py --verify
```

The root launcher runs the existing frozen and V2/V3 hash/lineage and unit suites, followed by new acceptance tests on the actual engines. The optional Playwright test exercises the workbench on a real browser. See the [verification guide](knight_a/research_audit_10dec/workbench/README.md#verify-the-actual-checkout) for test scope and limitations; do not treat fixture-only checks as numerical validation.

## Repository map and preservation

```text
run_knight.py                     # root entry point
knight_a/                         # original focused Direction A
  research_audit_10dec/            # archived extensions and results
    workbench/                     # integrated local HTTP API and browser UI
    uncertainty_v3/                # model/graph uncertainty and MIRT
    scalable_v2/                   # particle inference
    extraction_v2/                 # review-gated structure extraction
    factorial_v2/                  # controlled synthetic experiments
    multiskill/ and mirt_v2/       # earlier comparisons and fits
src/recon/ and docs/              # historical RECON-Ω project
```

The [original v1.1 handoff](https://github.com/MohammadAmanlou/RECON/tree/6247d9b9dd9e060d4662c356098b753e77d8982d/knight_a) is immutable on `knight-a-v1.1-delivery`. Historical [RECON-Ω README](https://github.com/MohammadAmanlou/RECON/blob/c1a4653db577083e26a5d72ff2608880eb32210c/README.md) is preserved at the previous commit. No historical branch, source, fit or result was removed to make this entry page cleaner.
