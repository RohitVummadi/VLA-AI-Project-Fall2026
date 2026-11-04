# Annotation guidelines, Week 3

## Schema and unit

Annotate one source-attributed reasoning text. Preserve clip ID, sample ID, model, seed, the original reviewed labels, and notes. Required fields are `long`, `lat`, `yield`, and `cause_entities`.

`long`: STOP, DECELERATE, MAINTAIN, ACCELERATE, UNKNOWN.
`lat`: KEEP, LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, TURN_LEFT, TURN_RIGHT, UNKNOWN.
`yield`: Boolean. `cause_entities`: a list of named cause categories.

## Protocol used by the supplied review

Label the immediate ego action. Ignore later clauses introduced by then, after, once, or next. Do not turn a lead vehicle's turn into an ego turn. If no clear action is stated, use UNKNOWN. The following are review conventions, not facts inferred from a trajectory:

- Stop, halt, or wait for: STOP. Slow down, brake, reduce speed, decelerate, decelerating, or deceleration: DECELERATE. Speed up or accelerate: ACCELERATE. Continue, cruise, maintain speed, or keep lane with no stated speed change: MAINTAIN.
- The supplied reviews interpret adapt speed as DECELERATE and keep distance as MAINTAIN unless the lead slows, brakes, or turns, which gives DECELERATE. These context-based choices need independent review.
- An explicit ego turn gives TURN_LEFT/RIGHT. Change or merge left/right gives LANE_CHANGE_LEFT/RIGHT. The supplied review also maps nudge left/right to lane change because the schema has no NUDGE label. This mapping can disagree with geometric lane-change thresholds and remains a limitation.
- Keep/stay in lane or continue straight gives KEEP. Under this review convention, a recognized longitudinal instruction without a lateral maneuver also gives KEEP. This is an assumption, not proof that the text explicitly states lane keeping.
- Yield/give way/let pass gives yield=true. Yield alone maps to DECELERATE under this review convention. Wait for gives STOP. Yield does not by itself establish a stop.

## Negation and ambiguity

No need to stop and do not stop must not produce STOP. Do not turn left must not produce TURN_LEFT. Negation is checked within the current clause; the parser supports a short local negation window, not arbitrary language. Human reviewers should read the complete sentence. Prefer UNKNOWN for unclear scope or incompatible actions whose order cannot be established.

## Causes

Parser output uses vehicle, pedestrian, cyclist, traffic_light, intersection, lane, barricade, curve, sign, cones, and obstruction. The supplied human sheet uses free-form phrases. Keep both representations intact. Their exact-string agreement is not a meaningful accuracy score. Keyword mention alone may not establish causation, and negated entities remain a known limitation.

## Review and evidence limits

Keep proposed labels separate from reviewed labels. Record the reviewer's name, date, protocol revision, and reasons for corrections in a future review. Do not fill those fields retroactively without evidence. The supplied sheet has all 50 reviewed rows but no reviewer identity per row. V2 has zero longitudinal/lateral/yield disagreements on these same 50 texts after rule changes. This is a development-set fit result. No held-out accuracy, inter-annotator agreement, or validated cause extraction is claimed. C1 remains a planned human-validation contribution until independent checks are recorded.
