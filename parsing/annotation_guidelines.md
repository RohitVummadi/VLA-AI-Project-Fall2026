# Annotation guidelines — Week 5 v4

## Schema and unit

Annotate one source-attributed reasoning text. Preserve clip ID, sample ID, model, seed, and per-row annotator metadata. Required fields are `long`, `lat`, `yield`, and `cause_entities`.

`long`: STOP, DECELERATE, MAINTAIN, ACCELERATE, UNSPECIFIED, UNKNOWN.
`lat`: KEEP, LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, TURN_LEFT, TURN_RIGHT, NUDGE_LEFT, NUDGE_RIGHT, UNSPECIFIED, UNKNOWN.
`yield`: Boolean. `cause_entities`: list of named causes.

**UNSPECIFIED** means the text does not mention that dimension. It is not a default and it is not a guess , it is the correct label when the text is silent.

## Week 5 v4 additions — draft for team review

These additions describe how human annotators should interpret the immediate ego action. They are a proposed rubric, not parser predictions or measured validation results. Agree and freeze this document with the parser before the fresh validation texts are labeled.

- Treat an immediate, unnegated ego statement such as “ease off”, “prepare to stop”, “approach cautiously”, or “creep” as DECELERATE when it expresses a current slowing or low-speed maneuver. An explicit current stop or a slowdown ending in a stop is STOP. Easing off the brake is not, by itself, a slowdown. If the text explicitly describes holding a steady low speed, use MAINTAIN; flag wording whose intended action remains unclear for human discussion.
- Label “adapt speed” or “adjust speed” DECELERATE when the stated context indicates slowing, such as a curve, speed bump, slowing lead, narrow lane, or a relevant speed restriction. If no speed direction or slowing context is stated, use UNKNOWN. If an explicit current acceleration is stated, label ACCELERATE rather than inferring slowing from a hazard mention alone.
- “Keep distance” with a lead that is slowing, moving slowly, stopped, or turning ahead is DECELERATE; with a steady lead or one simply directly ahead, it is MAINTAIN. Do not assign the lead vehicle’s action directly to the ego vehicle. Negation and context can change the interpretation.
- Record the ego vehicle’s **current** action in each field. A future action should not override an explicitly stated current action, and a future or negated yield should not be labeled as a current yield. Human annotators should consider the complete sentence, including a current clause after a future clause.
- If the immediate action, actor, or ordering is unclear, use UNKNOWN for that field or flag the case for later adjudication according to the agreed protocol. Do not use parser output or AI-generated suggestions as human labels.

## Protocol

Label the immediate ego action. Ignore actions described as occurring later, including those introduced by *then*, *after*, *once*, or *next*, while retaining an explicitly stated current action elsewhere in the sentence. Do not turn a lead vehicle's turn into an ego turn. If two dimensions are stated and one is future, annotate only the current one.

**Longitudinal.** Explicit stop, halt, come to a halt, or a slow-down that terminates in a stop: STOP. Slow down, brake, reduce speed, decelerate, slowing, decelerating, or adapt/adjust speed with a stated slowing reason (curve, speed bump, speed limit, slowing lead, intersection, narrow lane): DECELERATE. Speed up, accelerate, increase speed, resume speed: ACCELERATE. Maintain speed, keep speed, continue, proceed, cruise, or "continue" as the immediate action: MAINTAIN.

**Lateral.** Explicit ego turn: TURN_LEFT / TURN_RIGHT. Change or merge or split to the left/right: LANE_CHANGE_LEFT / LANE_CHANGE_RIGHT. Nudge, shift slightly, move over to clear: NUDGE_LEFT / NUDGE_RIGHT. Explicit keep lane, stay in lane, continue straight, hold lane, maintain lane, keep at the center of the lane: KEEP. Following a roadway curve without a lane change: UNSPECIFIED , curve-following is not "keep lane" language.

**Context rules.** "Adapt speed" with a slowing reason is DECELERATE; with no reason at all, UNKNOWN. "Keep distance" is MAINTAIN when the lead is steady or directly ahead in the same lane; it is DECELERATE when the lead is slowing, moving slowly, stopped, or turning ahead. "Wait for a gap" while driving is MAINTAIN, not STOP. "Remain stopped" and "stay stopped" are STOP.

**Yield.** Yield / give way / let pass / wait for: `yield = true`. Yield verb with no other stated speed action: DECELERATE. "Yield sign" and "yield-controlled" are nouns/adjectives, not ego yield actions.

## Negation and ambiguity

"No need to stop" and "do not stop" must not produce STOP. "Do not turn left" must not produce TURN_LEFT. Negation is checked within the current clause; the parser supports a short local negation window, not arbitrary language. Human annotators read the full sentence. Prefer UNKNOWN for unclear scope or incompatible actions whose order cannot be established.

## Causes

Parser output uses vehicle, pedestrian, cyclist, traffic_light, intersection, lane, barricade, curve, sign, cones, and obstruction. The human sheet uses free-form phrases. Both representations are retained. Keyword mention alone may not establish causation; negated entities remain a known limitation.

## Historical Week 4 results (v3 only)

Parser v3 was scored against the 150-row primary reference annotation set from the Week 4 traceable batch. Labels per `schema_v3_spec.md`, annotated by Student C.

| Field | Correct | Accuracy | Numerical ≥ 85% |
|---|---|---|---|
| `long` | 129 / 150 | 86.0% | above target |
| `lat` | 142 / 150 | 94.7% | above target |

Longitudinal errors cluster in the DECELERATE class (16 of 21 disagreements): unrecognized morphological variants ("slowing" vs "slow down"), comparative forms ("slower"), and "adapt speed + reason" constructions where the reason must independently imply deceleration. The parser is near-perfect on STOP, ACCELERATE, MAINTAIN, and UNSPECIFIED (100% on UNSPECIFIED in both fields). Lateral errors (8 of 150) are mostly the "gently steering left/right" ambiguity (NUDGE vs LANE_CHANGE vs UNSPECIFIED) and future-tense lane-change phrasings.

## Paired review and validation status

Rohit independently completed the same 150 texts on November 11, 2026. Before reconciliation, exact longitudinal agreement was 141/150 (94.0%), with nominal Cohen kappa 0.9143183549. Lateral agreement was 149/150 (99.3333%), with kappa 0.9908380161. All schema labels, including UNSPECIFIED and UNKNOWN, enter these unweighted calculations.

Isaac remains the selected primary reference. The ten differing texts are preserved, and no joint adjudication is claimed. These reference accuracies exceed the numerical target, but do not establish held-out check (c): ten texts overlap the original exclusion set, exact development exposure is unresolved, and parser freeze timing is unconfirmed. See `submission/week4/annotation/isaac_rohit_comparison/` for source sheets and differences.

## Independent validation protocol

Preserve stable text IDs, source provenance, and each annotator's name and date. Freeze parser and guidelines before scoring. Select untouched texts excluding development material; provide identical blind packets without parser predictions. Preserve both independent sheets and compute kappa before discussion. Resolve disagreements separately, then report field accuracies, confusion matrices and common errors. Do not tune on a scored batch; a revised parser needs a new untouched batch.

Earlier frozen annotation guidelines and experiment parser attributions remain preserved under `submission/week4/annotation/`. This merge does not revise those historical packets or retune either parser.

