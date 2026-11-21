# Annotation guidelines, Week 4 (v3 schema)

## Schema and unit

Annotate one source-attributed reasoning text. Preserve clip ID, sample ID, model, seed, and per-row annotator metadata. Required fields are `long`, `lat`, `yield`, and `cause_entities`.

`long`: STOP, DECELERATE, MAINTAIN, ACCELERATE, UNSPECIFIED, UNKNOWN.
`lat`: KEEP, LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, TURN_LEFT, TURN_RIGHT, NUDGE_LEFT, NUDGE_RIGHT, UNSPECIFIED, UNKNOWN.
`yield`: Boolean. `cause_entities`: list of named causes.

**UNSPECIFIED** means the text does not mention that dimension. It is not a default and it is not a guess — it is the correct label when the text is silent.

## Protocol

Label the immediate ego action. Ignore later clauses introduced by *then*, *after*, *once*, or *next*. Do not turn a lead vehicle's turn into an ego turn. If two dimensions are stated and one is future, annotate only the current one.

**Longitudinal.** Explicit stop, halt, come to a halt, or a slow-down that terminates in a stop: STOP. Slow down, brake, reduce speed, decelerate, slowing, decelerating, or adapt/adjust speed with a stated slowing reason (curve, speed bump, speed limit, slowing lead, intersection, narrow lane): DECELERATE. Speed up, accelerate, increase speed, resume speed: ACCELERATE. Maintain speed, keep speed, continue, proceed, cruise, or "continue" as the immediate action: MAINTAIN.

**Lateral.** Explicit ego turn: TURN_LEFT / TURN_RIGHT. Change or merge or split to the left/right: LANE_CHANGE_LEFT / LANE_CHANGE_RIGHT. Nudge, shift slightly, move over to clear: NUDGE_LEFT / NUDGE_RIGHT. Explicit keep lane, stay in lane, continue straight, hold lane, maintain lane, keep at the center of the lane: KEEP. Following a roadway curve without a lane change: UNSPECIFIED — curve-following is not "keep lane" language.

**Context rules.** "Adapt speed" with a slowing reason is DECELERATE; with no reason at all, UNKNOWN. "Keep distance" is MAINTAIN when the lead is steady or directly ahead in the same lane; it is DECELERATE when the lead is slowing, moving slowly, stopped, or turning ahead. "Wait for a gap" while driving is MAINTAIN, not STOP. "Remain stopped" and "stay stopped" are STOP.

**Yield.** Yield / give way / let pass / wait for: `yield = true`. Yield verb with no other stated speed action: DECELERATE. "Yield sign" and "yield-controlled" are nouns/adjectives, not ego yield actions.

## Negation and ambiguity

"No need to stop" and "do not stop" must not produce STOP. "Do not turn left" must not produce TURN_LEFT. Negation is checked within the current clause; the parser supports a short local negation window, not arbitrary language. Human annotators read the full sentence. Prefer UNKNOWN for unclear scope or incompatible actions whose order cannot be established.

## Causes

Parser output uses vehicle, pedestrian, cyclist, traffic_light, intersection, lane, barricade, curve, sign, cones, and obstruction. The human sheet uses free-form phrases. Both representations are retained. Keyword mention alone may not establish causation; negated entities remain a known limitation.

## Results

Parser v3 was scored against the 150-row held-out annotation set from the Week 4 traceable batch. Labels per `schema_v3_spec.md`, annotated by Student C.

| Field | Correct | Accuracy | Check (c) ≥ 85% |
|---|---|---|---|
| `long` | 129 / 150 | 86.0% | pass |
| `lat` | 142 / 150 | 94.7% | pass |

Longitudinal errors cluster in the DECELERATE class (16 of 21 disagreements): unrecognized morphological variants ("slowing" vs "slow down"), comparative forms ("slower"), and "adapt speed + reason" constructions where the reason must independently imply deceleration. The parser is near-perfect on STOP, ACCELERATE, MAINTAIN, and UNSPECIFIED (100% on UNSPECIFIED in both fields). Lateral errors (8 of 150) are mostly the "gently steering left/right" ambiguity (NUDGE vs LANE_CHANGE vs UNSPECIFIED) and future-tense lane-change phrasings.

******PUT IN K RESULTS HERE
