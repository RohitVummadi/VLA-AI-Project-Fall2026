# Reasoning intent parser

`intent.py` contains parser v2. `annotation_guidelines.md` defines the current protocol. Original v0 code and both original review sheets are preserved. `annotations_review_v2.csv` refreshes suggestions from the 50-row v1 sheet while preserving every reviewed field and note. Run `python3 -m scripts.regen_v1` to regenerate it.

The v2 rules correct missing lane-keeping defaults, keep-lane speed defaults, decelerating/deceleration forms, lead-vehicle turns, and negated ego turns. The lane-keeping default is an annotation assumption for recognized speed instructions, not evidence of explicit lateral language. Vague texts still return UNKNOWN.

`python3 -m scripts.week3_review` records disagreements on the supplied review set: v0 45/50, v1 28/50, v2 0/50 for longitudinal or lateral intent. Yield matches all 50. Rules were adjusted on these same texts, so this is a development-set fit check, not held-out accuracy. Cause entities use canonical categories and are not scored against the reviewers' free-form phrases. The v1 UNKNOWN-to-KEEP count is 23, not 24. Reviewer identity, an independent annotation check, and inter-annotator agreement are unavailable.
