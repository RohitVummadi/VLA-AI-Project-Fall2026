"""Strict output contract and reproducible bookkeeping."""
import hashlib
import json
import math
from pathlib import Path


def clip_seed(seed, clip_id):
    return int.from_bytes(hashlib.sha256(f'{seed}:{clip_id}'.encode()).digest()[:4], 'big')


def native(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Non-finite numeric output')
    return value


def validate_row(row):
    if not isinstance(row, dict):
        raise ValueError('Sample row must be a JSON object')
    required = {'clip_id', 'sample_id', 'model', 'temperature', 'seed', 'reasoning_text',
                'trajectory', 'log_prob', 'runtime_s', 'perturbation'}
    if required - row.keys():
        raise ValueError(f'Missing fields: {required - row.keys()}')
    for name in ['clip_id', 'model']:
        if not isinstance(row[name], str) or not row[name].strip():
            raise ValueError(f'{name} must be a nonempty string')
    for name in ['sample_id', 'seed']:
        if type(row[name]) is not int or row[name] < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    for name in ['temperature', 'runtime_s']:
        value = row[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number')
    if row['temperature'] <= 0 or row['runtime_s'] < 0:
        raise ValueError('Temperature must be positive and runtime nonnegative')
    if row['log_prob'] is not None and (isinstance(row['log_prob'], bool)
            or not isinstance(row['log_prob'], (int, float)) or not math.isfinite(row['log_prob'])):
        raise ValueError('log_prob must be null or a finite number')
    trajectory = row['trajectory']
    if not isinstance(trajectory, (list, tuple)) or len(trajectory) != 64 or any(
            not isinstance(p, (list, tuple)) or len(p) != 3 for p in trajectory):
        raise ValueError('Expected trajectory shape [64,3], xyz in ego frame')
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x)
           for p in trajectory for x in p):
        raise ValueError('Trajectory must contain finite numbers')
    if not isinstance(row['reasoning_text'], str) or not row['reasoning_text'].strip():
        raise ValueError('Reasoning text must be nonempty')
    json.dumps(row, allow_nan=False)
    return row


def encode_row(row):
    return json.dumps(validate_row(native(row)), allow_nan=False, ensure_ascii=False) + '\n'


def read_clips(args):
    clips = list(args.clip_ids or [])
    if args.clip_ids_file:
        path = Path(args.clip_ids_file).expanduser()
        if path.suffix == '.json':
            values = json.loads(path.read_text())
            if not isinstance(values, list):
                raise ValueError('Clip JSON must be a list of IDs')
            clips.extend(values)
        else:
            clips.extend(s.strip() for s in path.read_text().splitlines() if s.strip())
    if not clips or any(not isinstance(c, str) or not c.strip() or c != c.strip() for c in clips):
        raise ValueError('Supply nonempty clip IDs')
    if len(set(clips)) != len(clips):
        raise ValueError('Duplicate clip IDs would duplicate samples')
    return clips


def summarize(metrics, clips=1300, gpus=1):
    if not metrics:
        raise ValueError('No benchmark observations')
    if type(clips) is not int or clips < 1 or type(gpus) is not int or gpus < 1:
        raise ValueError('Projection clips and GPU count must be positive integers')
    for m in metrics:
        for name in ['inference_s', 'end_to_end_s', 'peak_allocated_bytes', 'peak_reserved_bytes']:
            value = m[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid metric {name}')
        if m['end_to_end_s'] < m['inference_s']:
            raise ValueError('End-to-end time cannot be shorter than inference')
        if m['peak_reserved_bytes'] < m['peak_allocated_bytes']:
            raise ValueError('Peak reserved memory cannot be smaller than peak allocated memory')
    seconds = [float(m['inference_s']) for m in metrics]
    mean = sum(seconds) / len(seconds)
    return {'observations': len(seconds), 'mean_inference_s_per_clip': mean,
            'max_peak_allocated_bytes': max(m['peak_allocated_bytes'] for m in metrics),
            'max_peak_reserved_bytes': max(m['peak_reserved_bytes'] for m in metrics),
            'projected_clips': clips, 'gpus': gpus,
            'projected_inference_gpu_hours': mean * clips * gpus / 3600,
            'mean_end_to_end_s_per_clip': sum(m['end_to_end_s'] for m in metrics) / len(metrics),
            'projected_end_to_end_gpu_hours': sum(m['end_to_end_s'] for m in metrics) / len(metrics) * clips * gpus / 3600}
