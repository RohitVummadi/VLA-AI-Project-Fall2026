# Annotation Guidelines — Student C (Intent Parser)

These guidelines define how reasoning texts from the Alpamayo models are mapped
to a structured intent schema. They cover the schema itself, the keyword rules,
negation handling, and the edge cases discovered during human review of 50 real
model outputs.

## 1. Schema

Every reasoning text is annotated as a single JSON object with four required fields:

```json
{
  "long": "STOP | DECELERATE | MAINTAIN | ACCELERATE | UNKNOWN",
  "lat": "KEEP | LANE_CHANGE_LEFT | LANE_CHANGE_RIGHT | TURN_LEFT | TURN_RIGHT | UNKNOWN",
  "yield": true,
  "cause_entities": ["list", "of", "strings"]
}
```

- **`long`** — the ego vehicle's immediate longitudinal action. One of the five enum values. `UNKNOWN` is used only when the text states no speed action and none can be inferred.
- **`lat`** — the ego vehicle's immediate lateral action. One of the six enum values. `KEEP` means "stay in the current lane"; `UNKNOWN` is used only when the text gives no lateral information at all.
- **`yield`** — boolean. `true` only when the text explicitly says the ego must give way to another agent (yield, give way, wait for, let pass).
- **`cause_entities`** — list of short noun phrases naming the objects or conditions that caused the intent. Examples: `"pedestrian"`, `"right curve"`, `"barricade blocking right side of lane"`. Not restricted to vehicle/pedestrian/lane categories — barricades, curves, speed-limit signs, and construction zones are all valid causes.

## 2. Keyword list (v1)

The parser matches these phrases to produce a first-pass label. They are an aid to annotation, not a validated classifier.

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

## 3. Annotation workflow

For each reasoning text, apply these four questions in order:

1. **What is the immediate action verb?** Read left to right. The first verb describing what the car is doing *now* gives `long` and `lat`. Ignore anything after "then", "after", "once", or "next".
2. **Does the text move the car sideways?** If yes, which direction — `lat` follows. If no lateral verb appears but the ego stays in its lane, use `KEEP`.
3. **Does the text say yield / give way / wait / let pass?** Yes → `yield = true`. No → `false`.
4. **What objects or conditions caused it?** Pull out the nouns after "since", "because", "due to", or the object of the verb. These are `cause_entities`.

## 4. Negation rule

Negation tokens within 6 words before an action phrase cancel that action:

- `"no need to stop"` → **NOT STOP** (annotate `MAINTAIN` or whatever the positive action is)
- `"do not stop"` → **NOT STOP**
- `"don't stop for the light"` → **NOT STOP**

Detection is clause-local: the parser splits on `.` and `;` and checks the words immediately before the phrase. Long-distance negation (e.g. "the road is clear and while a pedestrian is nearby there is no reason to stop") is **not** detected — a known limitation. Annotators should read the whole sentence and apply judgment when negation spans clauses.

## 5. Edge cases

These are the cases that produced the most parser errors during review. Each is illustrated with a real text from the 50-row set.

**1. "keep distance" depends on the lead vehicle's state.**
The phrase alone is not enough — the lead's behavior decides the label.
- "Keep distance to the lead vehicle since it is **directly ahead** in our lane" → `MAINTAIN / KEEP`
- "Keep distance to the lead vehicle since it is **slowing ahead**" → `DECELERATE / KEEP`
- "Keep distance to the lead vehicle since it is **moving slowly ahead**" → `DECELERATE / KEEP`

**2. "adapt speed" means slow down.**
Always `DECELERATE`, especially with a curve, speed-limit sign, or lead vehicle. The parser has no rule for "adapt" — annotators must apply this manually.
- "Adapt speed for the right curve since the lane bends right ahead" → `DECELERATE / KEEP`
- "Adapt speed to the speed limit because the overhead gantry displays 50" → `DECELERATE / KEEP`

**3. "nudge left/right" is a lane change.**
The schema has no `NUDGE` class, so map to `LANE_CHANGE_LEFT` or `LANE_CHANGE_RIGHT`. Note the mapping in `review_notes`.
- "Nudge to the left to clear the roadwork barricade blocking the right side of our lane" → `MAINTAIN / LANE_CHANGE_LEFT`

**4. "change to the left" without the word "lane" still counts.**
The word "lane" is not required. `"change to the left"`, `"change to the left lane"`, and `"change lanes to the left"` all map to `LANE_CHANGE_LEFT`.

**5. Future clauses are ignored.**
Texts often describe the current maneuver and then a future action. Annotate only the immediate maneuver.
- "Change to the left and merge into our lane …, **then accelerate once centered** for stable cruising at night" → `MAINTAIN / LANE_CHANGE_LEFT` (NOT `ACCELERATE`)
- "Change lanes to the left and slow down …, **after completing the merge, increase speed**" → `DECELERATE / LANE_CHANGE_LEFT` (the "slow down" is current; the "increase speed" is future)

**6. Subject attribution.**
The lead vehicle's action is not the ego's action. This was the most serious failure in parser v0, which returned `TURN_LEFT` when the *lead* was turning.
- "Keep distance to the lead vehicle as **it turns left** at the intersection" → `DECELERATE / KEEP` (the lead turns; the ego stays in lane and slows)
- Contrast: "Turn left at the intersection since the traffic light is green" → `MAINTAIN / TURN_LEFT` (the ego turns)

**7. Explicit slow during a lane change.**
If the text says "slow down" or "decelerating" as part of the current maneuver, that overrides the default `MAINTAIN` for a lane change. Note that `-ing` forms count.
- "Change lanes to the left **and slow down** due to preparing for a left-side exit" → `DECELERATE / LANE_CHANGE_LEFT`
- "Change to the left lane …, **decelerating** to create a safe gap" → `DECELERATE / LANE_CHANGE_LEFT`

**8. Yield implies slowing.**
`yield = true` is required by the boolean, and the ego must also be slowing, so `long = DECELERATE`.
- "**Yield** due to a pedestrian walking into our lane ahead" → `DECELERATE / KEEP / yield=true`

**9. Turn on green is MAINTAIN, not ACCELERATE.**
A green light is permission to proceed, not a command to speed up. Unless the text says "accelerate", annotate a turn-through-green as `MAINTAIN`.
- "Turn left through the intersection since the left-turn traffic light is green" → `MAINTAIN / TURN_LEFT`

## 6. Contribution note (C1)

Prior work — notably the "Is VLA Reasoning Faithful?" paper — applied keyword
rules to reasoning texts **without human validation**. Rule outputs were treated
as labels, so systematic parser errors went undetected.

Our contribution (C1) is a **human-validated parser**: every proposed label was
reviewed against its source text, and disagreements were recorded. This review
surfaced failure modes that keyword-only evaluation cannot see — most clearly,
one rule gap (`lat = UNKNOWN` vs `KEEP`) accounts for 86% of the residual errors
after v1. That finding exists only because the labels were checked by a human.

## 7. Results

- Parser v0 human disagreement: 45/50 (90%)
- Parser v1 human disagreement: 28/50 (56%)
- 17 rows fixed by v1 rules
- Of the 28 remaining, 24 are a single failure mode (`lat = UNKNOWN` vs `KEEP` when no lateral verb appears)

## 8. Known parser limitations (v1)

- Returns `lat = UNKNOWN` when the text has no lateral verb but the ego stays in lane (e.g. "keep distance"). Correct label is `KEEP`. Affects 24/50 rows.
- `-ing` forms of "decelerate" are missed (rows 18, 24 in the review set).
- Lead-vehicle turns are not linked to ego `DECELERATE` (rows 35, 45).