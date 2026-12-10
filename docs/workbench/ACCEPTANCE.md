# Workbench acceptance evidence

Tested code commit: 807a4ef57c13b60584f97c980ac08a6af529bc93.
GitHub Actions run: https://github.com/MohammadAmanlou/RECON/actions/runs/48649706166.
Ubuntu job 149521447008 and Windows job 149521447210 both completed successfully. Each ran 13 V3 tests, 40 V2 tests, five original tests, eight workbench tests (66 total), 46 V3 hash/lineage checks and 39 prior hash/lineage checks (85 total), plus original data SHA-256 validation. Both ran actual Chromium through direct localhost with the real research engines; no JavaScript page errors or external requests; manual/synthetic assessment, comparison, evidence, scaling, extraction, three exports and mobile layout passed. No new held-out evaluation.

The earlier run 48649178860 passed Ubuntu and failed Windows during V3 manifest verification. The subsequent portable verifier normalizes platform-specific path keys only and retains all original SHA-256 values; repository attributes preserve frozen bytes. Both platforms then passed. Original scientific source and result files unchanged.

The two PNG previews are resized/quantized copies of actual browser screenshots from the successful Ubuntu job of run 48649178860 (artifact 16455349828), not fixture screenshots. The UI was unchanged by the portability fix. The final code-commit run contains its own browser screenshots. The present documentation-only update does not modify executable code.

Remaining boundaries: applicant-machine launch not yet observed; no independent educational annotation or human efficacy validation; synthetic results only. The original delivery branch remains frozen at 6247d9b.
