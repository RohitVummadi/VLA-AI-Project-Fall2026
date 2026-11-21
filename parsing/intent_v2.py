"""Rule-based parser for the Week 3 intent schema (v2).

v1 vs v0:
- first explicit action wins; no UNKNOWN on multi-action text
- future clauses ("then / after / once") stripped before matching
- adds "nudge", "change to the left/right", "adapt speed", "keep distance",
  "maintain a safe gap", "keep at the center of the lane", "in our lane"
- subject guard: "lead vehicle ... turning left" does not set ego TURN_LEFT
- cause_entities expanded beyond the original five categories
"""
import re

LONG = ("STOP", "DECELERATE", "MAINTAIN", "ACCELERATE", "UNKNOWN")
LAT = ("KEEP", "LANE_CHANGE_LEFT", "LANE_CHANGE_RIGHT", "TURN_LEFT", "TURN_RIGHT", "UNKNOWN")


def _has(text, patterns):
    return any(re.search(p, text) for p in patterns)


def _split_future(text):
    """Drop clauses describing what happens after the current maneuver."""
    return re.split(r"\b(?:then|after|once|subsequently|next)\b", text)[0]


def parse_intent(reasoning_text):
    if not isinstance(reasoning_text, str) or not reasoning_text.strip():
        raise ValueError("reasoning_text must be a nonempty string")

    text = reasoning_text.lower()
    text = text.replace("don't", "do not").replace("doesn't", "does not").replace("cannot", "can not")
    text = re.sub(r"[,;.!?]+", " . ", text)
    text = re.sub(r"[^a-z0-9 .]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    immediate = _split_future(text)

    def positive(patterns, source=None):
        source = immediate if source is None else source
        for pattern in patterns:
            for match in re.finditer(rf"\b{pattern}\b", source):
                before = source[:match.start()].rsplit(".", 1)[-1]
                if not re.search(r"(?:no need to|do not|does not|not|never)\s+(?:\w+\s+){0,3}$", before):
                    return True
        return False

    # ---- LONG: first explicit action wins ----
    actions = {
        "STOP": (r"stop", r"come to a halt", r"halt", r"wait for"),
        "DECELERATE": (r"slow down", r"decelerat(?:e|es|ing|ion)", r"reduce speed", r"brake",
                       r"adapt speed", r"slow for"),
        "ACCELERATE": (r"accelerate", r"speed up", r"increase speed"),
        "MAINTAIN": (r"maintain speed", r"keep speed", r"continue", r"proceed",
                     r"cruise", r"maintain a safe (?:gap|distance)",
                     r"maintain safe following"),
    }

    hits = []
    for label, patterns in actions.items():
        for pattern in patterns:
            for match in re.finditer(rf"\b{pattern}\b", immediate):
                before = immediate[:match.start()].rsplit(".", 1)[-1]
                if re.search(r"(?:no need to|do not|does not|not|never)\s+(?:\w+\s+){0,3}$", before):
                    continue
                hits.append((match.start(), label))
                break
    long = sorted(hits)[0][1] if hits else None

    if long is None and positive((r"keep distance",)):
        if _has(text, (r"slowing", r"moving slowly", r"braking", r"slows ahead",
                       r"turn(?:s|ing)? left", r"turn(?:s|ing)? right")):
            long = "DECELERATE"
        else:
            long = "MAINTAIN"

    yield_intent = positive((r"yield", r"give way", r"let .*? pass", r"allow .*? to pass"))
    if long is None and yield_intent:
        long = "DECELERATE"

    # ---- LAT: subject-aware first lateral action ----
    def ego_turn(patterns):
        for pattern in patterns:
            for match in re.finditer(rf"\b{pattern}\b", immediate):
                before = immediate[max(0, match.start() - 30):match.start()]
                clause_before = immediate[:match.start()].rsplit(".", 1)[-1]
                if re.search(r"(?:no need to|do not|does not|not|never)\s+(?:\w+\s+){0,3}$", clause_before):
                    continue
                if re.search(r"(?:lead vehicle|bus|car ahead|it is|truck ahead).*$", before):
                    continue
                return True
        return False

    if ego_turn((r"turn left", r"turning left", r"left turn")):
        lat = "TURN_LEFT"
    elif ego_turn((r"turn right", r"turning right", r"right turn")):
        lat = "TURN_RIGHT"
    elif positive((r"change lanes? to the left", r"change to the left",
                   r"move to the left lane", r"merge left", r"merge to the left",
                   r"lane change (?:to the )?left", r"nudge (?:to the )?left")):
        lat = "LANE_CHANGE_LEFT"
    elif positive((r"change lanes? to the right", r"change to the right",
                   r"move to the right lane", r"merge right", r"merge to the right",
                   r"lane change (?:to the )?right", r"nudge (?:to the )?right")):
        lat = "LANE_CHANGE_RIGHT"
    elif positive((r"stay in (?:the |our |its )?lane", r"keep (?:the |our )?lane",
                   r"keep at the center of the lane", r"in (?:our|the|its) lane",
                   r"continue straight")):
        lat = "KEEP"
    else:
        lat = "UNKNOWN"

    # Default longitudinal = MAINTAIN when a lateral maneuver is underway
    # and the text states no explicit speed change.
    if long is None and lat in ("KEEP", "LANE_CHANGE_LEFT", "LANE_CHANGE_RIGHT", "TURN_LEFT", "TURN_RIGHT"):
        long = "MAINTAIN"

    long = long or "UNKNOWN"
    # The supplied review protocol assumes lane keeping for speed-only instructions.
    if lat == "UNKNOWN" and long != "UNKNOWN":
        lat = "KEEP"

    # ---- cause_entities ----
    causes = [name for name, patterns in {
        "vehicle": (r"\bvehicle\b", r"\bcar\b", r"\btruck\b", r"\bbus\b", r"\blead\b"),
        "pedestrian": (r"\bpedestrian\b", r"\bperson\b"),
        "cyclist": (r"\bcyclist\b", r"\bbicycle\b"),
        "traffic_light": (r"\btraffic light\b", r"\bred light\b", r"\bstoplight\b",
                          r"\bleft turn light\b", r"\bgreen light\b"),
        "intersection": (r"\bintersection\b", r"\bcrossroad\b"),
        "lane": (r"\blane\b", r"\bshoulder\b"),
        "barricade": (r"\bbarricade\b", r"\bconstruction barrier\b", r"\broadwork\b"),
        "curve": (r"\bcurve\b", r"\bbend\b", r"\bcurve warning sign\b"),
        "sign": (r"\bwarning sign\b", r"\bgantry\b", r"\bspeed limit\b"),
        "cones": (r"\bcones?\b",),
        "obstruction": (r"\bobstruction\b", r"\bblocking\b"),
    }.items() if _has(text, patterns)]

    return {"long": long, "lat": lat, "yield": yield_intent, "cause_entities": causes}