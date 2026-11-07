# Annotation guidelines, Week 4, parser v3

## Unit and fields

Label the immediate ego action stated by one reasoning text. Keep its stable ID and original text unchanged. Retain model, clip ID, sample ID, seed and run provenance in a separate source manifest when available. Each independent annotation row must contain `id`, `reasoning_text`, `long`, `lat`, `annotator_name` and `annotation_date` (YYYY-MM-DD).

`long`: STOP, DECELERATE, MAINTAIN, ACCELERATE, UNSPECIFIED, UNKNOWN.

`lat`: KEEP, NUDGE_LEFT, NUDGE_RIGHT, LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, TURN_LEFT, TURN_RIGHT, UNSPECIFIED, UNKNOWN.

UNSPECIFIED means that dimension is omitted. UNKNOWN means that dimension is mentioned but its intended action or direction is unclear or contradictory. These labels have different meanings. Use no default longitudinal or lateral action.

## Label rules

- Stop, halt or wait for: STOP. Slow down, brake, reduce speed or decelerate: DECELERATE. Speed up or accelerate: ACCELERATE. Explicitly maintain/keep speed or cruise: MAINTAIN.
- Keep lane, stay in lane or continue straight: KEEP. A speed-only instruction, such as “slow down for the pedestrian,” has lat=UNSPECIFIED. A lateral-only instruction, such as “keep lane,” has long=UNSPECIFIED.
- Nudge left/right, shift slightly left/right, or move over left/right to clear an obstacle: NUDGE_LEFT/RIGHT. An explicit move to another lane, lane change or merge: LANE_CHANGE_LEFT/RIGHT. An ego turn: TURN_LEFT/RIGHT.
- Do not infer ego action from the lead vehicle, from a road curve, or from an entity merely being in the lane. Do not infer speed maintenance from lane keeping.
- Ignore later actions introduced by then, after, once or next. If actions contradict each other and their order is unclear, use UNKNOWN for that field. Slowing to a stop is coherent; label STOP.
- Negated actions are not positive instructions. Read the entire sentence to judge scope. If a dimension is mentioned only in a negated or unclear instruction, use UNKNOWN unless another positive instruction resolves it.

The historical parser convention maps “adapt speed” and standalone yield language to DECELERATE. This is a provisional language convention, not a trajectory observation. Reviewers should follow an agreed interpretation recorded before annotation; record unresolved ambiguous wording in a separate note. The parser's short negation window and subject guard do not handle arbitrary language.

The parser retains `yield` and `cause_entities` for compatibility. The Week 4 accuracy and agreement score cover `long` and `lat`. Causes use the existing canonical categories and are not validated by this protocol.

## Independent held-out review

1. Select 150 new texts from development outputs, excluding all texts used to write earlier rules. Include stop, deceleration, nudge, lane-change and turn language. Preserve selection provenance and check duplicates/overlap before claiming a held-out sample.
2. Give each annotator an identical blind copy. Do not include parser suggestions or another annotator's labels. Each person labels independently and records their own name and date on every row. Do not invent identities or backfill dates.
3. Preserve both completed independent files. Compute longitudinal and lateral Cohen's kappa before discussion or adjudication. Resolve disagreements together in a third file and retain the original labels and resolution notes.
4. Freeze the exact parser source hash before scoring. Compare its longitudinal and lateral labels with the adjudicated labels; report separate accuracies and confusion matrices, and the ten most common errors.
5. Do not revise parser rules after looking at scores or errors on this batch. A revised parser needs a different untouched annotation batch for a new test. If the text batch has already been used for rule changes, classify it as development data.

## Agreement score

For each text field that is neither UNSPECIFIED nor UNKNOWN, award 1 for an exact trajectory-label match; 0.5 for STOP versus DECELERATE, NUDGE versus LANE_CHANGE in the same direction, or LANE_CHANGE versus TURN in the same direction; and 0 otherwise. Average the included fields. If neither text field is included, return 0.5. Unknown trajectory labels receive no agreement credit for specified text fields.

## Current evidence

V3 is implemented and checked with synthetic examples. The original 50-text reviews remain historical development evidence. Neither those checks nor a blank 150-text annotation sheet establishes held-out accuracy, kappa or human validation.
