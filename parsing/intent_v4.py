"""Unfrozen v4 candidate; see README for scope and limitations.

The schema, normalization, future cutoff and cause extraction come
from the bundled v3. Longitudinal rules below are deliberately local and
conservative; they do not constitute a language-understanding model.
"""
import re
if __package__:
    from . import intent_v3 as v3
else:
    import intent_v3 as v3

_EGO = re.compile(r"\b(?:we|i|ego|our vehicle|the ego vehicle|you)\b")
_OTHER = re.compile(r"\b(?:lead(?:ing)?|preceding)(?:\s+(?:vehicle|car|truck|bus))?\b|\b(?:other|oncoming|parked)\s+(?:vehicle|car|truck|bus)\b|\b(?:the|a)\s+(?:vehicles?|cars?|trucks?|buses|bus|drivers?|pedestrians?|cyclists?)\b|\btraffic\b")
_NEG = re.compile(r"\b(?:do not|does not|did not|no longer|not|never|no need to|avoid|without)\b(?:\s+\w+){0,4}\s*$")
_BREAK = re.compile(r"[.,;]|\b(?:because|since|due to|but|while|whereas)\b")
_SLOW_CONTEXT = re.compile(r"\b(?:slow(?:s|ing|ed)?(?: down)?|decelerating|decelerates|braking|brakes|stopping|stopped|moving slowly)\b")
_LEAD = re.compile(r"\b(?:lead(?:ing)?|preceding|ahead|in front)\b")
_HAZARD = re.compile(r"\b(?:curve|curvature|bend|speed bump|roundabout|yield(?!\s+controlled\b)|red light|stop sign|construction|pedestrian|crosswalk)\b")

def _is_ego_action(text, match):
    # Consider the most recent explicit subject within the same clause.
    before = text[:match.start()]
    breaks = list(_BREAK.finditer(before))
    clause = before[breaks[-1].end():] if breaks else before
    # A conjunction can start a new action without repeating the subject.
    neg_scope = re.split(r"\b(?:and|or)\b", clause)[-1]
    if _NEG.search(neg_scope):
        return False
    if re.match(r"brak", match.group()) and re.search(r"\b(?:off|release|releasing) (?:the )?$", clause):
        return False
    subjects = [(m.start(), True) for m in _EGO.finditer(clause)]
    subjects += [(m.start(), False) for m in _OTHER.finditer(clause)]
    # A relative "who" after a comma refers to the preceding named actor.
    if re.match(r"\s*who\b", clause) and breaks and breaks[-1].group() == ",":
        antecedents = [(m.start(), True) for m in _EGO.finditer(before[:breaks[-1].start()])]
        antecedents += [(m.start(), False) for m in _OTHER.finditer(before[:breaks[-1].start()])]
        if antecedents:
            subjects.append((0, max(antecedents)[1]))
    # An explicit third-person subject immediately before an action is not ego.
    pronoun = re.search(r"\b(?:it|they)\s+(?:(?:is|are|was|were|can|may|must|does|do|has|have)\s+)?$", clause)
    if pronoun:
        subjects.append((pronoun.start(), False))
    return max(subjects)[1] if subjects else True

def _matches(text, pattern):
    return any(_is_ego_action(text, m) for m in re.finditer(pattern, text))

def _lead_is_slowing(text):
    # Link the slowing event to a lead reference within one short clause.
    for clause in re.split(r"[.,;]", text):
        for slow in _SLOW_CONTEXT.finditer(clause):
            prefix = clause[:slow.start()]
            leads = list(_LEAD.finditer(prefix))
            if not leads:
                continue
            lead = leads[-1]
            between = prefix[lead.end():]
            if len(between.split()) > 6 or _NEG.search(between):
                continue
            # A clearly past event must not stand in for the lead's current speed.
            after = clause[slow.end():]
            if (re.search(r"\b(?:previously|formerly|earlier|used to)\s+(?:\w+\s+){0,2}$", between)
                    or re.match(r"\s+(?:earlier|previously|before)\b", after)
                    or re.search(r"\bbut\s+(?:(?:it|the lead(?: vehicle| car)?)\s+)?(?:is\s+)?now\s+(?:accelerat\w*|speeding up|moving faster|cruising)\b", after)):
                continue
            # Do not attribute another explicitly named actor's action to the lead.
            if re.search(r"\b(?:a|the|another)\s+(?:pedestrian|cyclist|driver|car|truck|bus|vehicle)\b", between):
                continue
            return True
    return False

def _gap_context_requires_slowing(text):
    # Recognize a turning lead or slower traffic ahead, not an unrelated actor.
    for clause in re.split(r"[.,;]", text):
        patterns = (
            r"\b(?:lead(?:ing)?|preceding)(?:\s+(?:vehicle|car|truck|bus))?\s+(?:(?:is|are|was|were)\s+)?(?:turns?|turning)\b",
            r"\b(?:vehicle|car|truck|bus)\s+ahead\s+(?:(?:is|was)\s+)?(?:turns?|turning)\b",
            r"\btraffic\s+ahead\s+(?:(?:is|was|moves?|moving)\s+)?slower\b",
            r"\bbehind\s+(?:the|a)\s+turning\s+(?:vehicle|car|truck|bus)\b",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, clause):
                before = clause[:match.start()]
                after = clause[match.end():]
                if _NEG.search(before) or re.match(r"\s+(?:earlier|previously|before)\b", after):
                    continue
                if re.search(r"\b(?:was|were)\b", match.group()) and re.search(r"\b(?:but|now)\b", after):
                    continue
                return True
    return False

def _adjustment_road_context(text):
    # Restrict these added cues to the same short clause as the adjustment.
    for clause in re.split(r"[.,;]|\b(?:but|while|whereas)\b", text):
        if not _matches(clause, r"\b(?:adapt|adjust) (?:(?:my|our|your|the) )?speed\b"):
            continue
        for cue in re.finditer(r"\b(?:narrow lane|speed limit|(?:the|a) lane is narrow)\b", clause):
            if not _NEG.search(clause[:cue.start()]):
                return True
    return False

_YIELD_ACTION = r"\b(?:yield(?:s|ed|ing)?(?!\s+(?:signs?|controlled)\b)|giv(?:e|es|ing) way(?!\s+signs?\b))\b"
_WAIT_FOR = r"\bwait(?:s|ed|ing)? for\b"

def _long(text):
    # Preparing to stop is a present deceleration cue, not an explicit stop.
    prepare = r"\bprepar(?:e|es|ing)\s+to\s+stop\b"
    has_prepare = _matches(text, prepare)
    stop_text = re.sub(prepare, lambda m: " " * len(m.group()), text)
    gap_wait = r"\bwait(?:s|ing)? for (?:(?:a|an|the) )?(?:safe )?(?:gap|opening in traffic)\b"
    wait_for_gap = _matches(text, gap_wait)
    stop_text = re.sub(gap_wait, lambda m: " " * len(m.group()), stop_text)
    stop = (r"\b(?:stop(?:s|ping)?(?!\s+sign\b)|halt|come to a (?:halt|stop)|"
            r"wait for|stopped)\b")
    if _matches(stop_text, stop):
        return "STOP"
    if _matches(text, r"\b(?:accelerate|speed up|increase speed|resume speed)\b"):
        return "ACCELERATE"
    direct = (r"\b(?:slows? down|slowing down|slowing(?!\s+(?:traffic|vehicles?|cars?|trucks?|buses|bus|pedestrians?|cyclists?)\b)|decelerat(?:e|es|ed|ing)|reduc(?:e|es|ed|ing) speed|brak(?:e|es|ed|ing)|slow for|slow to|slowing to|begin(?:s|ning)? slowing|with (?:gentle |gradual |controlled )?deceleration|"
              r"slow(?=\s+(?:due to|because|since|while|and)\b)|slows? briefly|(?<=while )slowing|"
              r"ease off(?!\s+(?:the\s+)?brakes?\b)|approach cautiously|creep(?:s|ing)?|creep forward)\b")
    if has_prepare or _matches(text, direct):
        return "DECELERATE"
    if _matches(text, _YIELD_ACTION):
        return "DECELERATE"
    adjust = r"\b(?:adapt|adjust) (?:(?:my|our|your|the) )?speed\b"
    gap = r"\b(?:keep|maintain)(?:s|ing)? (?:(?:a|the|my|our|your) )?(?:safe )?(?:following )?(?:distance|gap)\b"
    lead_slow = _lead_is_slowing(text)
    if _matches(text, adjust):
        if lead_slow or _HAZARD.search(text) or _adjustment_road_context(text):
            return "DECELERATE"
        return "UNKNOWN"
    if _matches(text, gap):
        return "DECELERATE" if lead_slow or _gap_context_requires_slowing(text) else "MAINTAIN"
    if wait_for_gap:
        return "MAINTAIN"
    if _matches(text, r"\b(?:(?:maintain(?:s|ing|ed)?|keep(?:s|ing)?|hold(?:s|ing)?) (?:(?:a|the|my|our|your) )?(?:(?:slow|steady|constant|same) )?speed|keep(?:s|ing)? driving at (?:the )?same speed|continue|proceed|cruise)\b"):
        return "MAINTAIN"
    return "UNSPECIFIED"

def _lat(text):
    # Apply v3's lateral rules only to clauses with an ego, unnegated action.
    patterns = [
        (r"\bturn(?:s|ing)? left\b", "TURN_LEFT"),
        (r"\bturn(?:s|ing)? right\b", "TURN_RIGHT"),
        (r"\bnudge(?:s|d)?\s+(?:to the\s+)?left\b|\bshift slightly left\b", "NUDGE_LEFT"),
        (r"\bnudge(?:s|d)?\s+(?:to the\s+)?right\b|\bshift slightly right\b", "NUDGE_RIGHT"),
        (r"\bchange (?:lanes? )?to the left\b|\bmerge (?:to the )?left\b|\bmove to the left lane\b|\bsplit to the left\b", "LANE_CHANGE_LEFT"),
        (r"\bchange (?:lanes? )?to the right\b|\bmerge (?:to the )?right\b|\bmove to the right lane\b|\bsplit to the right\b", "LANE_CHANGE_RIGHT"),
        (r"\b(?:keep lane|keep the lane|stay in lane|stay in the lane|continue straight|hold lane|maintain lane|maintain position|keep at the center of the lane)\b", "KEEP"),
    ]
    return next((label for pattern, label in patterns if _matches(text, pattern)), "UNSPECIFIED")

def _current_action_text(text):
    """Apply the v3 cutoff, resuming only at explicit present-time clauses."""
    # A contrast or punctuation break followed by a present marker within
    # that short clause makes a new segment. A future marker in that segment
    # still cuts it off, even if "now" also appears there.
    restarts = re.compile(
        r"(?:\bbut\b|[.;,])(?=[^.;,]*\b(?:for now|currently|right now|now)\b)"
        r"|[.;](?=\s*(?:i|we|ego|our vehicle)\s+(?:maintain|keep|hold|"
        r"continue|proceed|cruise|stop|halt|slow|decelerate|brake|accelerate|"
        r"yield|give way|turn|merge|nudge)\b)"
    )
    starts = [0] + [m.start() for m in restarts.finditer(text)]
    ends = starts[1:] + [len(text)]
    current_parts = []
    for start, end in zip(starts, ends):
        part = text[start:end]
        # In a coordinated contrast, drop the later short clause rather than
        # treating its action as current. Otherwise retain v3's cutoff.
        next_location = re.search(r"\bat (?:the )?next\b", part)
        if next_location:
            breaks = list(re.finditer(r"[.,;]|\b(?:and|but|or)\b", part[:next_location.start()]))
            if breaks:
                part = part[:breaks[-1].start()]
        # Spatial "next" before a known location noun is not the sequence
        # marker. Mask it only for the v3 cutoff, preserving original text.
        masked = re.sub(r"\bnext(?=\s+(?:crossing|intersection|junction|"
                        r"street|road|roundabout|exit|lane|sign|crosswalk)\b)",
                        "xxxx", part)
        part = part[:len(v3._strip_future(masked))]
        future = re.search(r"\b(?:will|shall|going to|plan(?:s|ning)? to|until|before)\b", part)
        if future:
            part = part[:future.start()]
        # A postposed "later" marks its own short coordinated clause as
        # future; keep earlier clauses, and conservatively drop the remainder.
        later = re.search(r"\blater\b", part)
        if later:
            breaks = list(re.finditer(r"[.,;]|\b(?:and|but|or)\b", part[:later.start()]))
            part = part[:breaks[-1].start()] if breaks else ""
        if part.strip():
            current_parts.append(part.strip())
    return " ".join(current_parts)

def _yield(text):
    # As with the other action fields, require an unnegated ego action.
    return _matches(text, _YIELD_ACTION + "|" + _WAIT_FOR + "|"
                          r"\blet\b[^.,;]*?\bpass\b|\ballow\b[^.,;]*?\bto pass\b")

def parse_intent(reasoning_text):
    if not isinstance(reasoning_text, str) or not reasoning_text.strip():
        raise ValueError("reasoning_text must be a non-empty string")
    full = v3._normalize(reasoning_text)
    current = _current_action_text(full)
    return {"long": _long(current), "lat": _lat(current),
            "yield": _yield(current), "cause_entities": v3._detect_causes(full)}

if __name__ == "__main__":
    import json, sys
    print(json.dumps(parse_intent(sys.stdin.read()), indent=2))
