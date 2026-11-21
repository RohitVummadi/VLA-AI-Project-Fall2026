"""Evaluate saved clean dev predictions; no model inference or test data."""
import csv
import json
from pathlib import Path

import numpy as np
from eval.metrics import trajectory_metrics, HORIZON_STEPS

ROOT = Path(__file__).resolve().parents[1]


def read_dev():
    with (ROOT / 'configs/splits/dev.csv').open(newline='') as source:
        rows = list(csv.DictReader(source))
    manifest = {r['clip_id']: r for r in rows}
    if not rows or len(rows) != len(manifest):
        raise ValueError('Empty or duplicate dev IDs')
    return manifest


def load_rows(path, manifest, revision):
    """Require full dev coverage, correct timing/frame/revision, and finite paths."""
    grouped = {}
    with Path(path).open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            clip = row['clip_id']
            if clip not in manifest:
                raise ValueError(f'{clip}: outside dev')
            if (row.get('frame') != 'ego_at_t0' or row.get('time_step_s') != 0.1
                    or row.get('t0_us') != int(manifest[clip]['t0_us'])
                    or row.get('dataset_revision') != revision):
                raise ValueError(f'{clip}: frame, timing or revision mismatch')
            if row.get('perturbation') is not None:
                raise ValueError('Only clean predictions are supported')
            path_array = np.asarray(row['trajectory'], dtype=float)
            if path_array.shape not in ((64, 2), (64, 3)) or not np.isfinite(path_array).all():
                raise ValueError(f'{clip}: invalid trajectory')
            grouped.setdefault(clip, []).append(row)
    if set(grouped) != set(manifest):
        raise ValueError(f'Expected {len(manifest)} dev clips; found {len(grouped)}')
    return grouped


def reduction_ci(default, oracle, resamples=5000, seed=42):
    """Percent reduction of mean ADE with a paired clip-bootstrap 95% interval."""
    default, oracle = np.asarray(default), np.asarray(oracle)
    if default.mean() <= 0:
        return {'reduction_percent': None, 'ci95_percent': None}
    reduction = float(100 * (1 - oracle.mean()/default.mean()))
    if len(default) < 2:
        return {'reduction_percent': reduction, 'ci95_percent': None}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        indices = rng.integers(len(default), size=len(default))
        denominator = default[indices].mean()
        if denominator <= 0:
            return {'reduction_percent': reduction, 'ci95_percent': None}
        values.append(100 * (1-oracle[indices].mean()/denominator))
    return {'reduction_percent': reduction,
            'ci95_percent': np.quantile(values, [.025, .975]).tolist()}


def evaluate(manifest, gt, default, samples):
    """Return aggregate rows, bootstrap summaries and auditable per-clip rows.

    Oracle minimizes ADE at 6.4s; every horizon uses that same
    trajectory. Random draws select one sample for all metrics. K subsets
    are prefixes sorted by sample_id. Stop/turn strata may overlap.
    """
    clips = sorted(manifest)
    configurations, counts = set(), set()
    ordered = {}
    for clip in clips:
        if len(gt[clip]) != 1 or len(default[clip]) != 1:
            raise ValueError('GT and default must have one row per clip')
        rows = sorted(samples[clip], key=lambda r: r['sample_id'])
        if [r['sample_id'] for r in rows] != list(range(len(rows))):
            raise ValueError('Sample IDs must be unique, contiguous and start at zero')
        ordered[clip] = rows
        counts.add(len(rows))
        for row in rows:
            configurations.add((row['model'], row['temperature']))
            if row['model'] != default[clip][0]['model']:
                raise ValueError('Default and sweep models differ')
        if default[clip][0].get('base_seed', default[clip][0].get('seed')) != 42:
            raise ValueError('Default must use seed 42')
    if len(counts) != 1 or len(configurations) != 1:
        raise ValueError('Use one model, temperature and K in each sweep file')
    baseline = trajectory_metrics(
        np.array([default[c][0]['trajectory'] for c in clips])[..., :2],
        np.array([gt[c][0]['trajectory'] for c in clips])[..., :2])
    records, checks, per_clip = [], [], []
    groups = {'all': list(range(len(clips)))}
    groups['stop_decelerate'] = [i for i,c in enumerate(clips) if manifest[c]['is_stop_or_deceleration'] == 'True']
    groups['turn_or_lane_change'] = [i for i,c in enumerate(clips) if manifest[c]['is_turn_or_lane_change'] == 'True']
    groups['neither'] = [i for i,c in enumerate(clips) if manifest[c]['is_stop_or_deceleration'] == manifest[c]['is_turn_or_lane_change'] == 'False']
    for k in (1, 2, 4, 8, 16, 32):
        if k > next(iter(counts)):
            continue
        scores = {method: {m: [] for m in baseline} for method in ('default', 'random', 'oracle')}
        for i, clip in enumerate(clips):
            candidates = np.array([r['trajectory'] for r in ordered[clip][:k]])[..., :2]
            truth = np.asarray(gt[clip][0]['trajectory'])[..., :2]
            metrics = trajectory_metrics(candidates, np.broadcast_to(truth, candidates.shape))
            draws = np.random.default_rng(42+i).integers(k, size=10)
            best = int(np.argmin(metrics['ade_6.4s']))
            for horizon in HORIZON_STEPS:
                for metric in ('ade', 'fde'):
                    name = f'{metric}_{horizon}'
                    values = {'default': float(baseline[name][i]),
                              'random': float(metrics[name][draws].mean()),
                              'oracle': float(metrics[name][best])}
                    for method, value in values.items():
                        scores[method][name].append(value)
                        per_clip.append(dict(clip_id=clip, k=k, method=method, metric=name, value_m=value))
        for group, indices in groups.items():
            if not indices:
                continue
            for method in scores:
                for metric, values in scores[method].items():
                    records.append(dict(k=k, stratum=group, n=len(indices), method=method,
                                        metric=metric, mean_m=float(np.mean(np.asarray(values)[indices]))))
        checks.append(dict(k=k, **reduction_ci(scores['default']['ade_6.4s'], scores['oracle']['ade_6.4s'])))
    model, temperature = next(iter(configurations))
    return records, {'model': model, 'temperature': temperature, 'headroom': checks}, per_clip


def run(gt_path, default_path, samples_path, output):
    manifest = read_dev()
    revision = (ROOT/'configs/dataset_revision.txt').read_text().strip()
    inputs = [load_rows(p, manifest, revision) for p in (gt_path, default_path, samples_path)]
    records, summary, per_clip = evaluate(manifest, *inputs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (('headroom.csv', records), ('per_clip.csv', per_clip)):
        with (output/filename).open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary.update(dataset_revision=revision, n_dev=len(manifest),
                   inputs=[str(Path(p).resolve()) for p in (gt_path, default_path, samples_path)],
                   oracle='minimum ADE at 6.4s; same candidate at every horizon',
                   strata='turn includes lane change; stop and turn groups overlap')
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return records, summary, per_clip
