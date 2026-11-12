"""Run the existing sampler while preserving each original K8 draw unchanged."""
from unittest.mock import patch

from sampling.k8_recovery import _check
from sampling.sample import main as sample_main


def keep_original_k8(result, k, infer_one, record_invalid, clip, seed):
    if k != 8:
        return result, 0
    _check(result, k)
    for slot in range(k):
        if not str(result[2]['cot'][0, 0, slot]).strip():
            record_invalid(dict(clip_id=clip, k=k, sample_id=slot, seed=seed,
                                attempt=0, reason='empty_reasoning', reasoning_text='',
                                rng_policy='single_joint_draw_no_retries'))
    # The sampler's normal row validation rejects a whole clip with any empty text.
    return result, 0


def main(argv=None):
    with patch('sampling.k8_recovery.recover_k8', keep_original_k8):
        return sample_main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
