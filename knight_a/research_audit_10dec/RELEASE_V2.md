# KNIGHT-A research extension — integrated v2 (10 December 2026)

## Status and scope

A complete runnable synthetic assessment research workflow with archived original delivery, exact inference, configurable importance-weighted and resample-move posterior engine, multiple diagnostic comparators, a six-dimensional Q-constrained MIRT baseline, controlled mismatch factorial, typed evidence extraction and reviewed graph compilation, offline demonstration, manifests, tests and raw outputs. This is **not** a publication-ready validated learner model or production educational diagnostic. Original delivery remains frozen. New extensions are separately versioned.

## Single entry point

From `knight_a/research_audit_10dec`:

```powershell
python -m pip install -r requirements_v2.txt
python knight_cli.py verify --original
python knight_cli.py assess --model hyperedge_dina --engine rm --simulate --out my_session.json
Start-Process .\demo_v2\demo.html
```

The `--original` flag also executes the frozen repository validator and original five Python tests. The integrated run archived here used `verify` without that flag because the local audit working directory does not contain the original repository; the applicant independently ran those checks on Windows successfully (see `pilots_07dec/LOCAL_REPLICATION_10DEC.md`). The archived real Chromium test is separate; its script expects a Linux Chromium executable and Playwright, not required for opening the HTML. The browser demo shows the four original fresh comparator arms, not the new MIRT or resample-move engines; those are CLI modules. No node installation is required to open the browser demo. Current extension test environment: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0; dependency bounds are intended to resolve on Python 3.10+, but this extended v2 suite has not been run on the applicant's Windows machine yet.

Manual CLI assessment omits `--simulate`; there is no hidden true profile or error score in the manual session. `--model` choices: `pairwise_dina`, `hyperedge_dina`, `pairwise_compensatory`; `--engine` choices: `exact`, `is`, `rm`. Exact reference restricted to K<=16; custom graph/bank input requires explicit parameters (not automatically calibrated). Use a new output file. Custom graph schema: `skills` (topological names), `parents` (child name → array of parent names), normally the output of the review-gated compiler; item bank: array of `id`, `question`, `options` (letter → text), `key`, `skills`, `family`. A manually supplied custom graph is caller-controlled, not authenticated as human-reviewed. The synthetic and manual session outputs are illustrative, not evaluation evidence.

## Reproduce experiments (new directories only)

```powershell
python knight_cli.py reproduce scale --out runs/scale_01
python knight_cli.py reproduce factorial --out runs/factorial_01
python knight_cli.py reproduce multiskill --out runs/cdm_01
python knight_cli.py reproduce mirt --out runs/mirt_01
python knight_cli.py extract --documents extraction_v2/documents.json --vocabulary extraction_v2/vocabulary.json --out candidates_01.json
python knight_cli.py compile --vocabulary extraction_v2/vocabulary.json --candidates candidates_01.json --reviews extraction_v2/reviews_pending.json --out graph_01.json
```

Each reproduction of a fixed evaluation seed set is a replication, not a new independent test. Never retune on evaluated worlds or overwrite results. Manifest and raw records for the original runs are supplied below. `verify` checks the original audit SHA256 list, source/protocol hashes and frozen fit lineage, then runs the extension unit suites in independent subprocesses.

## Evidence index

| Module | Actual evidence |
|---|---|
| [Independent replay](INTERIM_EVIDENCE_REPORT.md) | 60 original held-out worlds reconstructed, 300 world-method rows including exploratory diagnostics; original ZIP still unavailable |
| [Fresh CDM comparator](multiskill/README.md) | 60 new worlds, four arms, 240 rows; no stable universal hyperedge advantage |
| [Interactive demo](demo_v2/README.md) | real Chromium, 96 steps and 10,623 scalar comparisons with Python; eight complete sessions |
| [Local replication](pilots_07dec/LOCAL_REPLICATION_10DEC.md) | original five Python tests and two original pilots reproduced on Windows; local Node unavailable |
| [Scalable v2](scalable_v2/README.md) | exact/IS/RM, 150 records, K=6–100; exact-reference quality only through K=14 |
| [Factorial v2](factorial_v2/README.md) | all 16 cells, 12 seeds, four pipelines, 768 records; parameter and mechanism sensitivity |
| [Extraction v2](extraction_v2/README.md) | five source excerpts, typed evidence, review gate and synthetic integration test; no independent annotation |
| [MIRT v2](mirt_v2/README.md) | 60 new worlds, five arms, 300 rows; MIRT weaker under current setup; convergence cap/warnings documented |
| [Integrated Python tests](integrated_tests_log.txt) | 40 tests passed, 39 hash/fit-lineage checks (see exact count in log) |

## Scientific gates still open

- Human student response validation; authentic Q tags and independent instructor-reviewed prerequisites.
- Original raw delivery ZIP and original histories beyond the recovered summaries; original results remain distinct from independent replay.
- Realistic larger item banks and larger-history accuracy/scalability validation beyond K=14. The K=100 numerical benchmark is not an educational efficacy result.
- A stronger converged MIRT fit, quadrature sensitivity and aligned mastery acquisition under a newly frozen protocol; current fit reached its cap and all mapping slopes hit the bound.
- Reliable extraction evaluation on independent unseen annotated text and agreement measurement; no fabricated approval or F1.
- Independent confirmatory structural study, including matched prevalence and broader latent model classes; no claim that hypergraphs are inherently superior to general Bayesian networks.
- Joint structure uncertainty beyond the original two-component mixture, formal literature comparison and publication-level novelty assessment. This release intentionally retains the original research question rather than silently expanding into a different project.
- Local Windows execution of the new integrated suite, and applicant's actual browser interaction.
