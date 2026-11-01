# Reasoning intent parser

`intent.py` supplies a first-pass, rule-based parser for the assignment schema: `long`, `lat`, `yield`, and `cause_entities`. It uses only explicit phrases. It returns `UNKNOWN` when it sees no supported action or conflicting longitudinal actions. Negated action phrases are ignored. Entity matches are limited to vehicle, pedestrian, traffic light, intersection, and lane terms.

The included rules are an annotation aid, not a validated classifier. The source records, rule predictions, and blank review columns are in `annotations_review.csv`. Review each text and correct the proposed labels before calling the set human-validated. Texts are real model outputs from Student A; the rule labels are new provisional annotations.

Run `python -m unittest tests.test_intents -v` from the repository root.
