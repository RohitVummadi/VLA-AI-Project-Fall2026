"""Week 5 parser candidate for indirect statements of deceleration."""
import re

from parsing import intent_v3 as v3


DECELERATE = (
    r'\bease off\b', r'\bprepare to stop\b', r'\bapproach cautiously\b',
    r'\bcreep(?:ing)?\b', r'\badapt speed\b',
)
LEAD_SLOWING = re.compile(
    r'\b(?:lead (?:vehicle|car)|(?:vehicle|car|truck) ahead)\b[^.;]{0,35}'
    r'\b(?:slow(?:s|ing)?|decelerat\w*|brak\w*|moving slowly)\b'
)
LEAD_PRONOUN_SLOWING = re.compile(r'\bit (?:is )?(?:slows|slowing|moving slowly|decelerating|braking)\b')


def parse_intent(reasoning_text):
    result = v3.parse_intent(reasoning_text)
    immediate = v3._strip_future(v3._normalize(reasoning_text))
    main, reason = v3._split_main_reason(immediate)
    if result['long'] == 'STOP':
        without_prepare = re.sub(r'\bprepare to stop\b', 'prepare', main)
        if without_prepare == main or v3._detect_long(without_prepare, reason, immediate) == 'STOP':
            return result
    if result['long'] == 'ACCELERATE':
        return result
    keep_distance = v3._has_positive(main, (r'\bkeep (?:a safe )?distance\b',))
    lead_slowing = LEAD_SLOWING.search(reason) or (
        re.search(r'\b(?:lead (?:vehicle|car)|vehicle ahead)\b', main) and LEAD_PRONOUN_SLOWING.search(reason))
    if v3._has_positive(main, DECELERATE) or (keep_distance and lead_slowing):
        result['long'] = 'DECELERATE'
    return result
