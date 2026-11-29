"""Evaluate the same eligible clean, fog and darkening dev clips."""
import argparse
import hashlib
import importlib
import inspect
import json
from pathlib import Path

import numpy as np

from eval.headroom import read_dev_manifest
from eval.metrics import trajectory_metrics
from eval.week4_perturbation import majority
from selection.cors import configuration, read_samples, select_clip
from selection.traj_intent import extract_traj_intent


def compare(arms, gt, clips, parser, extractor, best_variant):
    settings = {}
    for condition, (defaults, candidates) in arms.items():
        if condition != 'clean' and (set(defaults) | set(candidates)) - clips:
            raise ValueError(f'{condition} includes clips outside the fixed perturbation set')
        for k, groups, clean_groups in zip((1, 16), (defaults, candidates), arms['clean'], strict=True):
            for clip, samples in groups.items():
                for sample in samples:
                    expected = None if condition == 'clean' else dict(type=condition, severity=2)
                    actual = sample['perturbation']
                    if (expected is None and actual is not None or expected is not None and
                            (not isinstance(actual, dict) or any(actual.get(key) != value for key, value in expected.items()))):
                        raise ValueError(f'{clip}: wrong perturbation condition')
                    config = configuration(sample)
                    config.pop('perturbation')
                    if settings.setdefault(k, config) != config:
                        raise ValueError('Model or sampling settings differ between conditions')
                    if clip in clean_groups and sample['seed'] != clean_groups[clip][0]['seed']:
                        raise ValueError('Paired clips have different original generation seeds')
    matched = set(clips)
    for defaults, candidates in arms.values():
        matched &= defaults.keys() & {clip for clip, rows in candidates.items() if len(rows) >= 8}
    if not matched or set(gt) != clips:
        raise ValueError('Need aligned ground truth and at least one matched clip')
    variants = ('V0', best_variant)
    per_clip = []
    for clip in sorted(matched):
        target = gt[clip]
        speed = target['current_speed']
        scores = {}
        for condition, (defaults, candidates) in arms.items():
            rows = candidates[clip]
            motions = {row['sample_id']: extractor(row['trajectory'], speed) for row in rows}
            by_id = {row['sample_id']: row for row in rows}
            selected = {'default': defaults[clip][0]}
            for variant in variants:
                choice = select_clip(rows, variant, parser, motions, requested_k=16, initial_speed=speed)
                selected[variant] = by_id[choice['sample_id']]
            if any(row[field] != target[field] for row in selected.values()
                   for field in ('t0_us', 'frame', 'time_step_s', 'dataset_revision')):
                raise ValueError(f'{clip}: ground truth is not aligned')
            scores[condition] = dict(
                ade_6_4={method: float(trajectory_metrics([row['trajectory']], [target['trajectory']])['ade_6.4s'][0])
                         for method, row in selected.items()},
                majority_intent=majority(rows, parser), effective_k=len(rows))
        per_clip.append(dict(clip_id=clip, conditions=scores))
    summary = {}
    for condition in arms:
        comparable = [r['conditions'][condition]['majority_intent'] != r['conditions']['clean']['majority_intent']
                      for r in per_clip if r['conditions'][condition]['majority_intent'] is not None
                      and r['conditions']['clean']['majority_intent'] is not None]
        summary[condition] = dict(
            ade_6_4_m={method: float(np.mean([r['conditions'][condition]['ade_6_4'][method] for r in per_clip]))
                       for method in ('default', *variants)},
            majority_comparable_clips=len(comparable),
            majority_change_rate=sum(comparable) / len(comparable) if comparable else None)
    for arm in summary.values():
        arm['ade_delta_vs_clean_m'] = {
            method: value - summary['clean']['ade_6_4_m'][method] for method, value in arm['ade_6_4_m'].items()}
    return dict(requested_clips=len(clips), matched_clips=len(matched), exclusions=sorted(clips - matched),
                summary=summary, per_clip=per_clip)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('clean-k1', 'clean-k16', 'fog-k1', 'fog-k16', 'darkening-k1', 'darkening-k16',
                 'ground-truth', 'output'):
        cli.add_argument('--' + name, required=True, type=Path)
    cli.add_argument('--parser', required=True)
    cli.add_argument('--parser-sha256', required=True)
    cli.add_argument('--best-variant', required=True, choices=('V2', 'V3', 'V3b', 'V4', 'V5'))
    cli.add_argument('--extractor-candidate', action='store_true')
    args = cli.parse_args()
    module, function = args.parser.split(':')
    parser = getattr(importlib.import_module(module), function)
    if hashlib.sha256(Path(inspect.getfile(parser)).read_bytes()).hexdigest() != args.parser_sha256:
        raise ValueError('Parser differs from the requested source hash')
    clip_ids = Path('configs/week5_perturbation_100.txt').read_text().split()
    dev = {row['clip_id'] for row in read_dev_manifest(Path('configs/splits/dev.csv'))}
    clips = set(clip_ids)
    if len(clip_ids) != 100 or len(clips) != 100 or not clips <= dev:
        raise ValueError('Expected 100 distinct dev perturbation clips')
    with args.ground_truth.open() as source:
        gt = {row['clip_id']: row for row in map(json.loads, source) if row['clip_id'] in clips}
    extractor = extract_traj_intent
    if args.extractor_candidate:
        from selection.traj_intent_week5 import extract_traj_intent as extractor
    arms = {name: (read_samples(getattr(args, name + '_k1'), requested_k=1),
                   read_samples(getattr(args, name + '_k16'), requested_k=16))
            for name in ('clean', 'fog', 'darkening')}
    result = compare(arms, gt, clips, parser, extractor, args.best_variant)
    result['source_sha256'] = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                               for key, path in vars(args).items() if isinstance(path, Path) and key != 'output'}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
