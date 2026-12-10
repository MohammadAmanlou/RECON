# KNIGHT-A research audit — 10 December 2026

This versioned directory contains the full original audit package (14 files), including both PNG figures, raw 300 world-method rows, logs, test suite and SHA256 checksums. The frozen delivery at `6247d9b9dd9e060d4662c356098b753e77d8982d` is preserved on its existing branch. Statements in the archived report about no repository writes refer to the time of the audit, before this publication.

Read [the evidence report](INTERIM_EVIDENCE_REPORT.md) first. These are exploratory analyses of previously inspected synthetic worlds, not a fresh confirmatory experiment. No admission or funding material is included.

```bash
cd knight_a/research_audit_10dec
python -m pip install -r requirements.txt
python -m unittest test_replay -v
```

Run `python replay_audit.py` in a copied directory if preserving the checked-in run: it overwrites the two generated JSON files. Use `paired_from_original.py` for the original raw evaluation output once recovered. Original repository tests and live browser rendering remain separate gates.
