"""Field agreement for parsed text and extracted trajectory intent."""

from collections.abc import Mapping

from parsing.intent import LAT, LONG


def agreement_score(text_intent, trajectory_intent):
    """Mean field match over specified text fields; return 0.5 if none exist."""
    scores = []
    for field, labels in (("long", LONG), ("lat", LAT)):
        for intent in (text_intent, trajectory_intent):
            if not isinstance(intent, Mapping) or intent.get(field) not in labels:
                raise ValueError(f"Intent requires a valid {field} label")
        text, trajectory = text_intent[field], trajectory_intent[field]
        if text in ("UNSPECIFIED", "UNKNOWN"):
            continue
        pair = {text, trajectory}
        if text == trajectory:
            scores.append(1.0)
        elif field == "long" and pair == {"STOP", "DECELERATE"}:
            scores.append(0.5)
        elif field == "lat" and any(pair == {f"{a}_{direction}", f"{b}_{direction}"}
                                    for direction in ("LEFT", "RIGHT")
                                    for a, b in (("NUDGE", "LANE_CHANGE"),
                                                 ("LANE_CHANGE", "TURN"))):
            scores.append(0.5)
        else:
            scores.append(0.0)
    return sum(scores) / len(scores) if scores else 0.5
