# Annotation Guidelines — Student C (Intent Parser)

## Schema
{long, lat, yield, cause_entities}

## Keyword list (v1)

| Field | Phrases |
|---|---|
| long STOP | stop, come to a halt, halt, wait for |
| long DECELERATE | slow down, decelerat*, reduce speed, brake, adapt speed, slow for |
| long ACCELERATE | accelerate, speed up, increase speed |
| long MAINTAIN | maintain speed, keep speed, continue, proceed, cruise, maintain a safe gap, maintain safe following |
| lat KEEP | keep lane, stay in lane, in our lane, keep at the center of the lane, continue straight |
| lat LANE_CHANGE_LEFT | change to the left, change lanes to the left, merge left, nudge left |
| lat LANE_CHANGE_RIGHT | change to the right, change lanes to the right, merge right, nudge right |
| lat TURN_LEFT | turn left, turning left, left turn |
| lat TURN_RIGHT | turn right, turning right, right turn |
| yield=true | yield, give way, let ... pass, allow ... to pass |

## Negation rule
Tokens within 6 words before an action phrase can negate it:
- "no need to stop" → NOT STOP
- "do not stop" → NOT STOP
- "don't stop for the light" → NOT STOP
Detection is clause-local (split on `.` / `;`). Long-distance negation is not detected — a known limitation.

## Edge cases

1. **"keep distance" depends on lead state.** "directly ahead" → MAINTAIN. "slowing" / "moving slowly" / "turning left ahead" → DECELERATE.
2. **"adapt speed"** → DECELERATE. Always. Especially with curves, speed-limit signs, or lead vehicles.
3. **"nudge left/right"** → LANE_CHANGE_LEFT/RIGHT. Schema has no NUDGE class; note in `review_notes`.
4. **"change to the left" (no "lane")** still counts as LANE_CHANGE_LEFT. The word "lane" is not required.
5. **Future clauses are ignored.** "then accelerate", "after completing", "once centered" — annotate the immediate maneuver, not the future one.
6. **Subject attribution.** "Keep distance to the lead vehicle as it turns left" → lat = KEEP (the *lead* turns; the ego does not). v0 mislabeled these as TURN_LEFT.
7. **Explicit slow during a lane change.** "change lanes and slow down" → DECELERATE + LANE_CHANGE_LEFT. The `-ing` forms ("decelerating", "with deceleration") also count.

## Results
- v0 human disagreement: 45/50 (90%)
- v1 human disagreement: 28/50 (56%)
- 17 rows fixed by v1 rules
- Of the 28 remaining, 24 are a single failure mode (`lat = UNKNOWN` vs `KEEP` when no lateral verb appears)

## Known parser limitations (v1)
- Returns `lat = UNKNOWN` when text has no lateral verb but ego stays in lane (e.g. "keep distance"). Correct label is KEEP. Affects 24/50 rows.
- `-ing` forms of "decelerate" are missed (rows 18, 24).
- Lead-vehicle turns are not linked to ego DECELERATE (rows 35, 45).