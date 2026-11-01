"""Temporary synthetic records for contract tests; never real model results."""
import json
from pathlib import Path


def fixture_row(clip='fixture', sample=0):
    return dict(clip_id=clip, sample_id=sample, model='fixture-only', temperature=0.6,
                seed=42, reasoning_text='<test & fixture>', trajectory=[[float(i), 0., 0.] for i in range(64)],
                log_prob=None, runtime_s=2.0, perturbation=None)


def benchmark_fixture(directory, k, repeat=0, clips=('a', 'b')):
    path = Path(directory)/f'k{k}_r{repeat}.jsonl'
    samples, metrics = [], []
    for clip in clips:
        for i in range(k):
            r = fixture_row(clip, i)
            r['runtime_s'] = 36
            samples.append(r)
        metrics.append(dict(clip_id=clip, k=k, seed=42, inference_s=36,
                            end_to_end_s=72, peak_allocated_bytes=5, peak_reserved_bytes=8))
    path.write_text(''.join(json.dumps(r)+'\n' for r in samples))
    path.with_suffix('.metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in metrics))
    path.with_suffix('.errors.jsonl').write_text('')
    path.with_suffix('.run.json').write_text(json.dumps(dict(status='complete', failures=0,
        successful_clips=len(clips), clip_ids=list(clips), settings=dict(k=k, warmup=1, seed=42))))
    return path
