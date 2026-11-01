"""Bounded recovery of empty-reasoning K=8 samples; no schema relaxation."""
import logging


def _check(result, k):
    xyz, rot, extra = result
    for value, expected in ((xyz, (1, 1, k, 64, 3)),
                            (rot, (1, 1, k, 64, 3, 3)),
                            (extra['cot'], (1, 1, k))):
        if tuple(value.shape) != expected:
            raise ValueError(f'Unexpected generation shape {tuple(value.shape)}; expected {expected}')


def recover_k8(result, k, infer_one, record_invalid, clip, seed):
    """Keep original pairs; retry empty slots twice using the current RNG stream.

    No calls, copies, shape checks, or RNG changes for K other than eight.
    The caller seeds once before the original batch. No retries are reseeded.
    """
    if k != 8:
        return result, 0
    _check(result, 8)
    xyz, rot, extra = result
    invalid = [i for i in range(8) if not str(extra['cot'][0, 0, i]).strip()]
    if not invalid:
        return result, 0
    # Clone tensors outside inference mode before assigning replacements.
    xyz = xyz.clone() if hasattr(xyz, 'clone') else xyz.copy()
    rot = rot.clone() if hasattr(rot, 'clone') else rot.copy()
    extra = dict(extra)
    # Object dtype prevents NumPy fixed-width strings truncating retry text.
    extra['cot'] = extra['cot'].astype(object).copy()
    calls = 0
    exhausted = []
    for slot in invalid:
        reasoning = str(extra['cot'][0, 0, slot])
        for attempt in range(3):
            event = dict(clip_id=clip, k=8, sample_id=slot, seed=seed,
                         attempt=attempt, reason='empty_reasoning',
                         reasoning_text=reasoning,
                         rng_policy='continue_seeded_clip_rng_without_reseeding')
            logging.warning('Rejected K=8 generation: %s', event)
            record_invalid(event)
            if attempt == 2:
                exhausted.append(slot)
                break
            candidate = infer_one()
            calls += 1
            _check(candidate, 1)
            new_xyz, new_rot, new_extra = candidate
            reasoning = str(new_extra['cot'][0, 0, 0])
            if reasoning.strip():
                xyz[0, 0, slot] = new_xyz[0, 0, 0]
                rot[0, 0, slot] = new_rot[0, 0, 0]
                extra['cot'][0, 0, slot] = reasoning
                break
    if exhausted:
        raise ValueError(f'K=8 recovery exhausted two retries for slots {exhausted}; '
                         'see malformed sidecar; clip remains incomplete')
    return (xyz, rot, extra), calls
