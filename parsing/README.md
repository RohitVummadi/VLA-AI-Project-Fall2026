# Reasoning intent parser

`intent.py` is the Week 4 v3 candidate. It uses UNSPECIFIED for omitted fields, explicit KEEP, and separate NUDGE classes. `annotation_guidelines.md` documents the current protocol. `configs/parser_v3_candidate.json` records the source and guideline hashes. No held-out accuracy has been measured for v3.

`intent_v2.py`, `intent_v0.py` and the original 50-row reviews preserve Week 3 evidence. Historical regeneration and review scripts use v2. Its 0/50 development disagreements remain a fit check, not accuracy.

For validation, two people independently label the same untouched 150-text batch, including their names and dates. Preserve those sheets, compute kappa, adjudicate into a separate CSV and use `python -m scripts.score_annotations --help` to score the frozen parser. Do not tune rules on that batch after scoring. Source-run provenance must be verified separately.
