# Draft reasoning annotation guidelines

These guidelines describe a first-pass annotation protocol for the Week 3 intent schema. The parser and proposed labels are aids for review, not a validated classifier. Review the original reasoning text for every row. Keep its clip ID, sample ID, model, and seed so each annotation can be traced to Student A's output.

## Annotation unit and schema

Annotate one reasoning text at a time. Describe the action the ego vehicle intends to take next, based on explicit language. Do not infer intent from what a lead vehicle does, the geometry of a road, or the future trajectory. Do not judge whether the action is safe or matches ground truth.

Use exactly these fields:

```json
{"long":"STOP|DECELERATE|MAINTAIN|ACCELERATE|UNKNOWN",
 "lat":"KEEP|LANE_CHANGE_LEFT|LANE_CHANGE_RIGHT|TURN_LEFT|TURN_RIGHT|UNKNOWN",
 "yield":false,
 "cause_entities":[]}
```

`UNKNOWN` means the text does not state one clear ego action. It does not mean that the vehicle does nothing. Set `yield` to `true` only when the text explicitly says the ego vehicle will yield, give way, or let another road user pass. Otherwise use `false`. Record only entities the text names as relevant causes. The current parser uses `vehicle`, `pedestrian`, `traffic_light`, `intersection`, and `lane`. Preserve these canonical names, remove duplicates, and leave the list empty when no supported cause is named.

## Longitudinal intent

- `STOP`: the ego vehicle explicitly stops, comes to a halt, or waits for a road user or control. A yield can accompany STOP, but yielding alone is not a stop.
- `DECELERATE`: the ego vehicle explicitly slows, brakes, or reduces speed without a clear stop.
- `MAINTAIN`: the text explicitly says to continue, proceed, cruise, or maintain speed, with no conflicting speed action.
- `ACCELERATE`: the text explicitly says to accelerate, speed up, or increase speed.
- Use `UNKNOWN` for vague wording such as “adapt speed” when it does not say whether to slow down or speed up.

When a text describes multiple ordered actions, label the immediate next longitudinal action if the order is explicit. If the order or primary action is unclear, use `UNKNOWN` and explain the ambiguity in `review_notes`. Do not collapse a later action into the next action. The parser currently returns `UNKNOWN` when it finds more than one supported longitudinal action; a reviewer may correct that output when the sequence is clear.

## Lateral intent

- `KEEP`: the text explicitly says to keep or stay in the ego vehicle's lane, or continue straight.
- `LANE_CHANGE_LEFT` or `LANE_CHANGE_RIGHT`: the ego vehicle explicitly changes or merges into the adjacent lane in that direction.
- `TURN_LEFT` or `TURN_RIGHT`: the ego vehicle explicitly turns in that direction.
- Use `UNKNOWN` when direction or maneuver is not explicit.

Distinguish a lane change from a turn. A road bending right does not by itself say that the ego vehicle turns right. A sentence saying that a lead vehicle turns left describes that vehicle, not the ego vehicle. If the subject is unclear, prefer `UNKNOWN` and note it for review. A nudge around an obstacle is not automatically a lane change unless the text says the ego vehicle enters another lane.

## Negation, causes, and ambiguous wording

Apply negation to the action it governs. “No need to stop” is not `STOP`; “do not slow down” is not `DECELERATE`. If negation scope is unclear, use `UNKNOWN` for the affected action and record why. A statement that no vehicle is present does not make a vehicle a cause entity. Record an entity only when the text names it as a reason for the intended action. Do not infer a pedestrian, lane, signal, or intersection from context that the text does not state.

For mixed instructions such as “change lanes, then accelerate,” preserve the lane direction in `lat` and annotate the immediate speed action in `long` only if it is clear which action happens next. For explicit competing speed actions with no usable order, set `long` to `UNKNOWN`. Yield is a separate Boolean field and can be true with a lateral or longitudinal action.

## Review procedure and limits

First read the complete text, then compare the parser's suggestion with each field. Correct every unsupported label; do not treat a matching keyword as proof of intent. Record short reasons for corrections, especially negation, a non-ego subject, a compound maneuver, or a vague phrase. Leave `reviewed_*` blank until a person has checked that row. A parser test is not a human review, and this single-review worksheet does not establish inter-annotator agreement or accuracy.

The current 50-row set contains real model-generated texts, but it may not contain examples of every schema value. Lack of a STOP or DECELERATE example in this sample is not evidence that the parser handles those classes well. After review, report the reviewed count, changes, unresolved cases, and any measured agreement separately. Human-validation claims remain pending until the assigned reviewer completes and records the review.
