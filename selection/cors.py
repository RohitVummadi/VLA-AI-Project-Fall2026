"""Select a medoid from one saved, aligned sampling configuration."""

import argparse
import hashlib
import importlib
import inspect
import json
from pathlib import Path

import numpy as np

from sampling.common import validate_row


WEEK4_VARIANTS = ('V0', 'V1', 'V2')
VARIANTS = (*WEEK4_VARIANTS, 'V3', 'V3b', 'V4', 'V5')

CONFIG_FIELDS = (
    'model', 'temperature', 'top_p', 'base_seed', 'frame', 'time_step_s',
    't0_us', 'max_generation_length', 'attention', 'cuda_graph', 'model_source',
    'model_revision_resolved', 'dataset_revision', 'software_versions',
    'upstream_python_source_sha256', 'perturbation_python_source_sha256',
)


def configuration(row):
    result = {key: row.get(key) for key in CONFIG_FIELDS}
    perturbation = row.get('perturbation')
    result['perturbation'] = (
        {key: value for key, value in perturbation.items() if key != 'seed'}
        if isinstance(perturbation, dict) else perturbation)
    return result


def group_samples(rows, *, requested_k=None):
    """Reject duplicates, mixed settings, and missing sample indices."""
    groups, seen, settings = {}, set(), None
    for row in rows:
        validate_row(row)
        key = (row['clip_id'], row['sample_id'])
        if key in seen:
            raise ValueError(f'Duplicate sample: {key}')
        seen.add(key)
        current = configuration(row)
        if settings is None:
            settings = current
        elif current != settings:
            raise ValueError('Mixed sampling configurations')
        groups.setdefault(row['clip_id'], []).append(row)
    if not groups:
        raise ValueError('No samples')
    counts = set()
    for clip, samples in groups.items():
        samples.sort(key=lambda row: row['sample_id'])
        if requested_k is not None:
            if samples[-1]['sample_id'] >= requested_k:
                raise ValueError(f'{clip}: sample ID exceeds requested K')
        elif [row['sample_id'] for row in samples] != list(range(len(samples))):
            raise ValueError(f'{clip}: expected contiguous sample IDs starting at zero')
        if len({row['seed'] for row in samples}) != 1:
            raise ValueError(f'{clip}: mixed sampling seeds')
        if any(row['perturbation'] != samples[0]['perturbation'] for row in samples):
            raise ValueError(f'{clip}: mixed perturbation seeds/settings')
        counts.add(len(samples))
    if requested_k is None and len(counts) != 1:
        raise ValueError('Clips have different sample counts')
    return groups


def read_samples(path, *, requested_k=None):
    rows = (json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
    return group_samples(rows, requested_k=requested_k)


def pairwise_ade(rows):
    xy = np.asarray([row['trajectory'] for row in rows], dtype=float)[..., :2]
    with np.errstate(over='ignore', invalid='ignore'):
        distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1).mean(axis=-1)
    if not np.isfinite(distances).all():
        raise ValueError('Pairwise ADE is nonfinite')
    return distances


def select_clip(rows, variant='V0', parser=None, trajectory_intents=None, *,
                requested_k=None, initial_speed=None):
    """Agreement variants use motion labels keyed by sample_id.

    Ties choose the group/medoid with the smallest sample ID. For V2 and V5,
    q is the winning group's total agreement divided by the candidate count.
    """
    groups = group_samples(rows, requested_k=requested_k)
    if len(groups) != 1:
        raise ValueError('select_clip accepts exactly one clip')
    clip, rows = next(iter(groups.items()))
    if variant not in VARIANTS:
        raise ValueError(f'variant must be one of {VARIANTS}')
    candidates = rows
    votes, q, intent = {}, None, None
    weights = []
    if variant != 'V0':
        if parser is None:
            raise ValueError(f'{variant} requires an explicit parser')
        from parsing.intent import LONG, LAT
        if variant != 'V1':
            from selection.agreement import agreement_score
            if trajectory_intents is None or set(trajectory_intents) != {
                    row['sample_id'] for row in rows}:
                raise ValueError(f'{variant} requires a motion intent for every sample ID')
            if any(type(key) is not int for key in trajectory_intents):
                raise ValueError('Motion-label sample IDs must be integers')
        for row in rows:
            label = parser(row['reasoning_text'])
            if (not isinstance(label, dict) or label.get('long') not in LONG
                    or label.get('lat') not in LAT):
                raise ValueError('Parser must return valid shared-schema long/lat labels')
            weight = (agreement_score(label, trajectory_intents[row['sample_id']], initial_speed=initial_speed)
                      if variant != 'V1' else 1.0)
            if not np.isfinite(weight) or not 0 <= weight <= 1:
                raise ValueError('Agreement score must be finite and in [0,1]')
            weights.append(weight)
            if variant in ('V1', 'V2', 'V5'):
                group_label = trajectory_intents[row['sample_id']] if variant == 'V5' else label
                key = (group_label['long'], group_label['lat'])
                entry = votes.setdefault(key, {'rows': [], 'weight': 0.0})
                entry['rows'].append(row)
                entry['weight'] += weight
    if votes:
        intent, winner = max(votes.items(), key=lambda item: (
            item[1]['weight'], -item[1]['rows'][0]['sample_id']))
        candidates = winner['rows']
        if variant in ('V2', 'V5'):
            q = winner['weight'] / len(rows)
    if variant == 'V4':
        filtered = [row for row, weight in zip(rows, weights) if weight >= 0.5]
        if len(filtered) >= 3:
            candidates = filtered
    distances = pairwise_ade(candidates)
    if variant in ('V3', 'V3b'):
        weights = np.asarray(weights)
        costs = distances @ (weights ** 2 if variant == 'V3b' else weights)
    else:
        costs = distances.mean(axis=1)
    index = int(np.argmin(costs))
    return {'clip_id': clip, 'variant': variant, 'sample_id': candidates[index]['sample_id'],
            'k': len(rows), 'selected_intent': list(intent) if intent else None,
            'q': q, 'stability': 1.0 if variant == 'V2' else None,
            'group_size': len(candidates),
            'mean_ade_to_group_m': float(distances[index].sum() / max(1, len(candidates)-1))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--parser', help='Explicit frozen module:function for V1 and later variants')
    p.add_argument('--trajectory-intents', type=Path,
                   help='JSONL with clip_id, sample_id, long, lat for agreement variants')
    p.add_argument('--requested-k', type=int, help='Allow dropped slots from a repaired run')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    groups = read_samples(a.input, requested_k=a.requested_k)
    parser = None
    if a.parser:
        module, separator, function = a.parser.partition(':')
        if not separator:
            p.error('--parser must be module:function')
        parser = getattr(importlib.import_module(module), function)
    labels = {}
    if a.trajectory_intents:
        for line in a.trajectory_intents.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row['clip_id'], row['sample_id'])
            if (not isinstance(key[0], str) or not key[0].strip()
                    or type(key[1]) is not int or key[1] < 0):
                raise ValueError('Motion labels require a clip ID and nonnegative integer sample ID')
            if key in labels:
                raise ValueError(f'Duplicate motion label: {key}')
            labels[key] = {'long': row['long'], 'lat': row['lat']}
        expected = {(clip, row['sample_id']) for clip, rows in groups.items() for row in rows}
        if set(labels) != expected:
            raise ValueError('Motion-label IDs must exactly match saved sample IDs')
    results = [select_clip(rows, a.variant, parser,
                          {row['sample_id']: labels[(clip, row['sample_id'])] for row in rows}
                          if a.trajectory_intents else None, requested_k=a.requested_k)
               for clip, rows in sorted(groups.items())]
    provenance = {'input_sha256': hashlib.sha256(a.input.read_bytes()).hexdigest(),
                  'configuration': configuration(next(iter(groups.values()))[0]),
                  'parser': a.parser,
                  'parser_source_sha256': (hashlib.sha256(Path(inspect.getfile(parser)).read_bytes()).hexdigest()
                                           if parser else None),
                  'trajectory_intents_sha256': (
                      hashlib.sha256(a.trajectory_intents.read_bytes()).hexdigest()
                      if a.trajectory_intents else None)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as output:
        for result in results:
            output.write(json.dumps(dict(result, **provenance), allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
