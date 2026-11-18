"""Field agreement for parsed text and extracted trajectory intent."""

from collections.abc import Mapping

from parsing.intent import LAT, LONG


def agreement_score(text_intent, trajectory_intent, *, initial_speed=None):
    """Mean field match over specified text fields; return 0.5 if none exist."""
    scores = []
    for field, labels in (("long", LONG), ("lat", LAT)):
        if not isinstance(text_intent, Mapping) or not isinstance(trajectory_intent, Mapping):
            raise ValueError(f"Intent requires a valid {field} label")
        text, trajectory = text_intent.get(field), trajectory_intent.get(field)
        if field == "lat" and trajectory == "KEEP_CURVE":
            trajectory = "KEEP"
        if text not in labels or trajectory not in labels:
            raise ValueError(f"Intent requires a valid {field} label")
        if text in ("UNSPECIFIED", "UNKNOWN"):
            continue
        pair = {text, trajectory}
        if text == trajectory:
            scores.append(1.0)
        elif field == "long" and pair == {"STOP", "DECELERATE"}:
            scores.append(0.5)
        elif field == "lat" and initial_speed is not None and initial_speed > 12 and (
                pair == {"TURN_LEFT", "KEEP"} or pair == {"TURN_RIGHT", "KEEP"}):
            scores.append(0.5)
        elif field == "lat" and any(pair == {f"{a}_{direction}", f"{b}_{direction}"}
                                    for direction in ("LEFT", "RIGHT")
                                    for a, b in (("NUDGE", "LANE_CHANGE"),
                                                 ("LANE_CHANGE", "TURN"))):
            scores.append(0.5)
        else:
            scores.append(0.0)
    return sum(scores) / len(scores) if scores else 0.5
