# Typed prerequisite extraction v2

This module accepts a JSON array of documents (`id`, `source`, `text`) and a user-defined concept vocabulary. It returns stable candidate IDs, source, exact text span offsets, mentions, rule/cue, relation class, parent set, child and reason. Explicit conjunction is required for a multi-parent candidate. Non-directional relations, negation, modality and unresolved scope remain unpromoted. It is a deterministic vocabulary-guided rule extractor, not an LLM or a validated prerequisite-discovery system.

## Run

```bash
python -m unittest -v test_extract
python extract.py extract --documents documents.json --vocabulary vocabulary.json --out new_candidates.json
python extract.py compile --vocabulary vocabulary.json --candidates new_candidates.json --reviews reviews_pending.json --out new_graph.json
```

A reviewer must supply an explicit candidate ID, approve/reject decision, reviewer name and justification before compilation. The compiler rejects unknown, ambiguous/non-directional, cyclic or incompatible parent sets and never unions separate relations into a conjunction. The reviewer field records an assertion, not authenticated identity. `model_from_graph` integrates reviewed graph and item tags with the scalable assessment engine; the nine tests include an end-to-end synthetic joint prerequisite example.

## Text demonstration and limits

Three new source sections from Georgia Tech Interactive Linear Algebra (2.5, 3.3, 5.4) and one regression fragment from section 5.2. Five short manually selected excerpts, as surfaced in the source HTML text (formula placeholders may be absent, original spelling retained). Output: two functional-dependency candidates, one uncertain relation, one association and one mathematical condition. The directed suggestions are determinant → characteristic polynomial → eigenvalues (method-specific, not universal prerequisites). No human reviewer has supplied independent annotations: the supplied review file is intentionally empty and the compiled graph contains no approved edges. No extraction accuracy metric is reported. The synthetic review-gate test is not a real human approval. The initial three-span smoke outputs are retained under `initial_smoke/` (before supplementing the corpus with the recipe and regression fragment). Sentences with unsupported syntax, complex negation scope, anaphora or omitted mathematical notation can be missed or misclassified; short manually selected evidence is not a corpus-level validation. Future work: independent instructor annotations on unseen full passages, relation-type agreement, precision/recall with abstentions, and graph-impact testing on external responses.
