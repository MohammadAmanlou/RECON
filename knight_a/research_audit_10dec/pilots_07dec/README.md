# Previously executed 7 December pilots

The two Python modules were recovered from the previously documented 7 December pilots and are included here to make them accessible in the repository. The output files preserve the previously recorded runs; no new execution or independent replication is claimed by this commit.

From the RECON root:

```bash
OPENBLAS_NUM_THREADS=1 python -m knight_a.scale_pilot
python -m knight_a.structure_pilot
```

Scale: 512 static importance-weighted particles, 20 candidate items, eight responses, ten seeds per size. Exact comparisons only for K=6 and K=10; K=20/50 execution cost only. ESS degeneracy and fixed bank/budget limit interpretation; no rejuvenation.

Structure: two hand-selected textbook spans and deterministic rules; method-specific functional dependencies, not universal pedagogical prerequisites. No independent annotation, precision/recall, LLM extraction or validated joint hyperedge. The learner example demonstrates sensitivity to assumptions, not learning. Source provenance is in the script.
