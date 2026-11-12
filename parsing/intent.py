"""Rule-based parser for the Week 4 intent schema (v3).

Only explicitly stated immediate ego actions populate longitudinal/lateral fields.
Omitted fields are UNSPECIFIED; ambiguous or contradictory actions are UNKNOWN.
"""
import re

LONG = ("STOP", "DECELERATE", "MAINTAIN", "ACCELERATE", "UNSPECIFIED", "UNKNOWN")
LAT = ("KEEP", "NUDGE_LEFT", "NUDGE_RIGHT", "LANE_CHANGE_LEFT",
       "LANE_CHANGE_RIGHT", "TURN_LEFT", "TURN_RIGHT", "UNSPECIFIED", "UNKNOWN")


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

    def positive(patterns, ego=False):
        for pattern in patterns:
            for match in re.finditer(rf"\b{pattern}\b", immediate):
                before = immediate[:match.start()].rsplit(".", 1)[-1]
                if re.search(r"(?:no need to|do not|does not|can not|not|never)\s+(?:\w+\s+){0,3}$", before):
                    continue
                if ego and re.search(r"(?:lead vehicle|bus|car ahead|it is|truck ahead).*$", before[-30:]):
                    continue
                return True
        return False

    actions = {
        "STOP": (r"stop", r"come to a halt", r"halt", r"wait for"),
        "DECELERATE": (r"slow down", r"decelerat(?:e|es|ing|ion)", r"reduce speed", r"brake",
                       r"adapt speed", r"slow for"),
        "ACCELERATE": (r"accelerate", r"speed up", r"increase speed"),
        "MAINTAIN": (r"maintain speed", r"keep speed", r"continue driving", r"cruise",
                     r"(?:continue|proceed) at (?:the same|constant) speed"),
    }
    stated = {label for label, patterns in actions.items() if positive(patterns)}
    if ("ACCELERATE" in stated and stated & {"STOP", "DECELERATE", "MAINTAIN"}
            or "MAINTAIN" in stated and stated & {"STOP", "DECELERATE"}):
        long = "UNKNOWN"
    elif stated:
        # Slowing to a stop states the stop outcome as well as deceleration.
        long = next(label for label in ("STOP", "DECELERATE", "ACCELERATE", "MAINTAIN") if label in stated)
    else:
        long = "UNKNOWN" if _has(immediate, (
            r"\b(?:speed|stop|halt|brake|accelerat\w*|decelerat\w*)\b",)) else "UNSPECIFIED"

    yield_intent = positive((r"yield", r"give way", r"let .*? pass", r"allow .*? to pass"))
    if long == "UNSPECIFIED" and yield_intent:
        long = "DECELERATE"

    lateral_actions = {
        "TURN_LEFT": (r"turn left", r"turning left", r"left turn"),
        "TURN_RIGHT": (r"turn right", r"turning right", r"right turn"),
        "LANE_CHANGE_LEFT": (r"change lanes? to the left", r"change to the left(?: lane)?",
                             r"move to the left lane", r"merge (?:to (?:the )?)?left",
                             r"lane change (?:to (?:the )?)?left"),
        "LANE_CHANGE_RIGHT": (r"change lanes? to the right", r"change to the right(?: lane)?",
                              r"move to the right lane", r"merge (?:to (?:the )?)?right",
                              r"lane change (?:to (?:the )?)?right"),
        "NUDGE_LEFT": (r"nudge (?:slightly )?(?:to (?:the )?)?left", r"shift slightly (?:to (?:the )?)?left",
                       r"shift (?:to (?:the )?)?left slightly", r"move over (?:to (?:the )?)?left(?: to clear)?"),
        "NUDGE_RIGHT": (r"nudge (?:slightly )?(?:to (?:the )?)?right", r"shift slightly (?:to (?:the )?)?right",
                        r"shift (?:to (?:the )?)?right slightly", r"move over (?:to (?:the )?)?right(?: to clear)?"),
        "KEEP": (r"stay in (?:the |our |its )?lane", r"keep (?:the |our )?lane",
                 r"keep at the center of the lane", r"continue straight"),
    }
    lateral = {label for label, patterns in lateral_actions.items() if positive(patterns, ego=True)}
    if "KEEP" in lateral and lateral & {"NUDGE_LEFT", "NUDGE_RIGHT"}:
        lateral.remove("KEEP")
    if len(lateral) > 1:
        lat = "UNKNOWN"
    elif lateral:
        lat = next(iter(lateral))
    else:
        # Mentions of other vehicles or road geometry do not specify ego motion.
        ambiguous = positive((r"(?:change|switch) lanes?", r"(?:nudge|shift slightly|move over)",
                              r"(?:we|ego) (?:should |will |must )?turn"), ego=True)
        negated = _has(immediate, (r"\b(?:do not|not|never) turn (?:left|right)\b",))
        lat = "UNKNOWN" if ambiguous or negated else "UNSPECIFIED"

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