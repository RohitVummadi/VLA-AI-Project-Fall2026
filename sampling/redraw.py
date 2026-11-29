"""Preserve valid samples and apply the Week 5 seeded redraw rule."""
from sampling.common import native


def slots(result, k):
    xyz, rotations, extra = result
    text = (extra or {}).get('cot')
    for value, shape in ((xyz, (1, 1, k, 64, 3)),
                         (rotations, (1, 1, k, 64, 3, 3)), (text, (1, 1, k))):
        if value is not None and tuple(value.shape) != shape:
            raise ValueError(f'Unexpected generation shape {tuple(value.shape)}; expected {shape}')
    for index in range(k):
        reasoning = text[0, 0, index] if text is not None else None
        if not isinstance(reasoning, str) or not reasoning.strip():
            yield None, 'empty_reasoning'
        elif xyz is None or rotations is None:
            yield None, 'missing_trajectory'
        else:
            try:
                sample = (reasoning, native(xyz[0, 0, index]), native(rotations[0, 0, index]))
            except ValueError:
                yield None, 'nonfinite_trajectory'
            else:
                yield sample, None


def redraw(result, k, infer_one, record, clip, seed):
    valid, raw_malformed, retries = [], 0, 0
    for index, (sample, reason) in enumerate(slots(result, k)):
        generation_seed = seed
        if reason:
            raw_malformed += 1
            event = dict(clip_id=clip, k=k, sample_id=index)
            record(dict(event, attempt=0, seed=seed, reason=reason))
            for attempt in (1, 2):
                generation_seed = seed + 1000 * attempt
                sample, reason = next(slots(infer_one(generation_seed), 1))
                retries += 1
                record(dict(event, attempt=attempt, seed=generation_seed, reason=reason))
                if sample is not None:
                    break
        if sample is not None:
            valid.append((index, *sample, generation_seed))
    return valid, raw_malformed, retries
