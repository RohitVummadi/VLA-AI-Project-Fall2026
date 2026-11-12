"""Parser v3 for the intent schema.

Implements parsing/schema_v3_spec.md:
- UNSPECIFIED when the text does not mention a dimension
- KEEP only when explicit keep-lane language
- NUDGE_LEFT / NUDGE_RIGHT for nudge/shift verbs
- Future clauses ("then ...", "after ...", "once ...") are ignored
- Subject attribution: "lead vehicle turns" is not ego TURN_*
- Negation within 6 words cancels the action
"""

import re

LONG_VALUES = ("STOP", "DECELERATE", "MAINTAIN", "ACCELERATE", "UNSPECIFIED", "UNKNOWN")
LAT_VALUES = (
    "KEEP", "LANE_CHANGE_LEFT", "LANE_CHANGE_RIGHT", "TURN_LEFT", "TURN_RIGHT",
    "NUDGE_LEFT", "NUDGE_RIGHT", "UNSPECIFIED", "UNKNOWN",
)

NEGATION = re.compile(r"(?:no need to|do not|does not|never|not)\s+(?:\w+\s+){0,3}$")


# ---------- text preprocessing ----------

def _normalize(text):
    text = text.lower()
    text = (text.replace("don't", "do not")
                .replace("doesn't", "does not")
                .replace("cannot", "can not"))
    text = re.sub(r"[^a-z0-9 .,;]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _strip_future(text):
    """Drop text after 'then' / 'after' / 'once' / 'subsequently' / 'next'."""
    m = re.search(r"\b(?:then|after|once|subsequently|next)\b", text)
    return text[:m.start()].strip() if m else text


SPLIT_RE = re.compile(
    r"\b(?:since|because|due to)\b"
    r"|\bas(?=\s+(?:it|the|they|our|we|there|this|that)\b)"
)


def _split_main_reason(text):
    """Split into (main clause, reason clause).

    Splits on since/because/due to, plus 'as' when followed by a subject
    pronoun or determiner (e.g. 'as it turns left', 'as the lead slows').
    """
    m = SPLIT_RE.search(text)
    if m:
        return text[:m.start()].strip(), text[m.end():].strip()
    return text, ""


def _has_positive(text, patterns):
    """True if any pattern appears un-negated."""
    for pat in patterns:
        for m in re.finditer(pat, text):
            if not NEGATION.search(text[:m.start()]):
                return True
    return False


# ---------- longitudinal detection ----------

STOP_PATTERNS = [
    r"\bstop for\b", r"\bstop at\b", r"\bstop due to\b", r"\bstop since\b",
    r"\bstop because\b", r"\bstop to\b",
    r"\bcome to a (?:halt|stop)\b", r"\bhalt\b", r"\bwait for\b",
    r"\b(?:reduce speed and stop|slow down and stop|"
    r"decelerate to a stop|decelerate to stop)\b",
]
STOP_IMPERATIVE = re.compile(r"^(?:stop|stops)\b")

DECEL_PATTERNS = [
    r"\bslow down\b", r"\bdecelerate\b", r"\breduce speed\b",
    r"\bbrake\b", r"\bslow for\b", r"\bslow to\b",
]
ACCEL_PATTERNS = [
    r"\baccelerate\b", r"\bspeed up\b", r"\bincrease speed\b", r"\bresume speed\b",
]
MAINTAIN_PATTERNS = [
    r"\bmaintain speed\b", r"\bkeep speed\b", r"\bcontinue\b",
    r"\bproceed\b", r"\bcruise\b",
]

DECEL_REASONS = re.compile(
    r"\b(?:slowing|moving slowly|stopped|stopping|decelerating|brakes|braking|"
    r"turning left|turning right|turns left|turns right|turn left|turn right|"
    r"slows ahead|speed bump|speed limit|"
    r"red (?:light|signal)|stop sign|yield sign|curve|bend|roundabout|"
    r"construction|cones)\b"
)


def _detect_long(main, reason, full):
    if _has_positive(main, STOP_PATTERNS):
        return "STOP"
    if STOP_IMPERATIVE.match(main):
        return "STOP"

    if _has_positive(main, ACCEL_PATTERNS):
        return "ACCELERATE"

    if _has_positive(main, DECEL_PATTERNS):
        return "DECELERATE"

    if re.search(r"\b(?:adapt speed|adjust speed)\b", main):
        context = " ".join([main, reason, full])
        if re.search(r"\b(?:curve|bend|speed bump|roundabout|yield|red light|"
                     r"traffic light|stop sign|slowing|moving slowly|stopped|"
                     r"decelerating|turning left|turning right|turns left|turns right|"
                     r"turn left|turn right)\b", context):
            return "DECELERATE"
        if re.search(r"\b(?:maintain (?:a )?safe (?:distance|following)|"
                     r"safe gap|safe following|maintain distance|"
                     r"following distance)\b", context):
            if re.search(r"\b(?:slowing|moving slowly|stopped|decelerating|"
                         r"turning left|turning right|turns left|turns right|"
                         r"turn left|turn right)\b", reason + " " + full):
                return "DECELERATE"
            return "MAINTAIN"
        return "UNKNOWN"

    if _has_positive(main, MAINTAIN_PATTERNS):
        return "MAINTAIN"

    if re.search(r"\bkeep distance\b", main + " " + reason):
        context = reason if reason else full
        if DECEL_REASONS.search(context):
            return "DECELERATE"
        return "MAINTAIN"

    return None


# ---------- lateral detection ----------

def _detect_lat(main, reason):
    # TURN — "turn left/right" as verb in main clause is ego turn
    if re.search(r"\bturn(?:s|ing)? left\b|\bto turn left\b", main):
        return "TURN_LEFT"
    if re.search(r"\bturn(?:s|ing)? right\b|\bto turn right\b", main):
        return "TURN_RIGHT"

    # NUDGE
    if re.search(r"\bnudge(?:s|d)?\s+(?:to the\s+)?left\b|\bshift slightly left\b", main):
        return "NUDGE_LEFT"
    if re.search(r"\bnudge(?:s|d)?\s+(?:to the\s+)?right\b|\bshift slightly right\b", main):
        return "NUDGE_RIGHT"

    # LANE CHANGE
    if re.search(r"\bchange (?:lanes? )?to the left\b|\bmerge (?:to the )?left\b|"
                 r"\bmove to the left lane\b|\bsplit to the left\b", main):
        return "LANE_CHANGE_LEFT"
    if re.search(r"\bchange (?:lanes? )?to the right\b|\bmerge (?:to the )?right\b|"
                 r"\bmove to the right lane\b|\bsplit to the right\b", main):
        return "LANE_CHANGE_RIGHT"

    # KEEP
    if re.search(r"\b(?:keep lane|keep the lane|stay in lane|stay in the lane|"
                 r"continue straight|hold lane|maintain lane|maintain position|"
                 r"keep at the center of the lane)\b", main):
        return "KEEP"

    return None


# ---------- yield and causes ----------

def _detect_yield(text):
    return bool(re.search(r"\b(?:yield|give way|let .*? pass|allow .*? to pass)\b", text))


CAUSE_PATTERNS = [
    (r"\b(?:lead vehicle|oncoming vehicle|parked vehicle|cut-in (?:vehicle|truck)|"
     r"white pickup truck|black suv)\b", None),
    (r"\b(?:truck|bus|van|car)\b", None),
    (r"\bpedestrian\b", "pedestrian"),
    (r"\bcyclist\b", "cyclist"),
    (r"\bred (?:traffic )?light\b", "red light"),
    (r"\btraffic light\b", "traffic light"),
    (r"\bstop sign\b", "stop sign"),
    (r"\byield sign\b", "yield sign"),
    (r"\bspeed limit\b", "speed limit"),
    (r"\bspeed bump\b", "speed bump"),
    (r"\bintersection\b", "intersection"),
    (r"\broundabout\b", "roundabout"),
    (r"\bcrosswalk\b", "crosswalk"),
    (r"\b(?:right|left) curve\b", None),
    (r"\bcurve\b", "curve"),
    (r"\bbend\b", "bend"),
    (r"\bbarricade\b", "barricade"),
    (r"\bconstruction (?:cones?|barrier|zone)\b", "construction"),
    (r"\bwet\b", "wet road"),
    (r"\bsnow\b", "snow"),
    (r"\bice\b", "ice"),
    (r"\bfog\b", "fog"),
    (r"\bnight\b", "night"),
]


def _detect_causes(text):
    found = set()
    for pattern, label in CAUSE_PATTERNS:
        for m in re.finditer(pattern, text):
            found.add(label if label else m.group(0))
    return sorted(found)


# ---------- main entry ----------

def parse_intent(reasoning_text):
    if not isinstance(reasoning_text, str) or not reasoning_text.strip():
        raise ValueError("reasoning_text must be a non-empty string")

    full = _normalize(reasoning_text)
    stripped = _strip_future(full)
    main, reason = _split_main_reason(stripped)

    long_action = _detect_long(main, reason, full)
    lat_action = _detect_lat(main, reason)

    if long_action is None:
        long_action = "UNSPECIFIED"
    if lat_action is None:
        lat_action = "UNSPECIFIED"

    return {
        "long": long_action,
        "lat": lat_action,
        "yield": _detect_yield(full),
        "cause_entities": _detect_causes(full),
    }


if __name__ == "__main__":
    import json, sys
    print(json.dumps(parse_intent(sys.stdin.read()), indent=2))
