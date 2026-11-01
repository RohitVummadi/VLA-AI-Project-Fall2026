"""Conservative rule-based parser for the Week 3 intent schema."""
import re

LONG = ("STOP", "DECELERATE", "MAINTAIN", "ACCELERATE", "UNKNOWN")
LAT = ("KEEP", "LANE_CHANGE_LEFT", "LANE_CHANGE_RIGHT", "TURN_LEFT", "TURN_RIGHT", "UNKNOWN")


def _has(text, patterns):
    return any(re.search(pattern, text) for pattern in patterns)


def parse_intent(reasoning_text):
    if not isinstance(reasoning_text, str) or not reasoning_text.strip():
        raise ValueError("reasoning_text must be a nonempty string")
    text = reasoning_text.lower().replace("don't", "do not").replace("doesn't", "does not").replace("cannot", "can not")
    text = re.sub(r"[,;.!?]+", " . ", text)
    text = re.sub(r"[^a-z0-9 .]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    def positive(patterns):
        for pattern in patterns:
            for match in re.finditer(rf"\b{pattern}\b", text):
                before = text[:match.start()].rsplit(".", 1)[-1]
                if not re.search(r"(?:no need to|do not|does not|not|never)\s+(?:\w+\s+){0,3}$", before):
                    return True
        return False

    actions = {
        "STOP": (r"stop", r"come to a halt", r"halt", r"wait for"),
        "DECELERATE": (r"slow down", r"decelerate", r"reduce speed", r"brake"),
        "ACCELERATE": (r"accelerate", r"speed up", r"increase speed"),
        "MAINTAIN": (r"maintain speed", r"keep speed", r"continue", r"proceed", r"cruise"),
    }
    detected = [label for label, phrases in actions.items() if positive(phrases)]
    long = detected[0] if len(detected) == 1 else "UNKNOWN"

    if positive((r"turn left", r"turning left", r"left turn")):
        lat = "TURN_LEFT"
    elif positive((r"turn right", r"turning right", r"right turn")):
        lat = "TURN_RIGHT"
    elif positive((r"change lanes? to the left", r"move to the left lane", r"merge left", r"lane change left")):
        lat = "LANE_CHANGE_LEFT"
    elif positive((r"change lanes? to the right", r"move to the right lane", r"merge right", r"lane change right")):
        lat = "LANE_CHANGE_RIGHT"
    elif positive((r"stay in (?:the )?lane", r"keep (?:the )?lane", r"continue straight")):
        lat = "KEEP"
    else:
        lat = "UNKNOWN"

    causes = [name for name, patterns in {
        "vehicle": (r"\bvehicle\b", r"\bcar\b", r"\btruck\b", r"\blead\b"),
        "pedestrian": (r"\bpedestrian\b", r"\bperson\b"),
        "traffic_light": (r"\btraffic light\b", r"\bred light\b", r"\bstoplight\b"),
        "intersection": (r"\bintersection\b", r"\bcrossroad\b"),
        "lane": (r"\blane\b", r"\bshoulder\b"),
    }.items() if _has(text, patterns)]
    yield_intent = positive((r"yield", r"give way", r"let .*? pass", r"allow .*? to pass"))
    return {"long": long, "lat": lat, "yield": yield_intent, "cause_entities": causes}
