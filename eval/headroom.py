"""Dev-only default/random/oracle metrics from saved samples and aligned GT."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from eval.metrics import paired_bootstrap_ci, trajectory_metrics
from selection.cors import configuration, group_samples


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_manifest(path, expected_clips):
    with Path(path).open(newline='') as source:
        rows = list(csv.DictReader(source))
    ids = {row['clip_id'] for row in rows}
    if len(rows) != expected_clips or len(ids) != expected_clips or not all(ids):
        raise ValueError(f'The manifest must contain exactly {expected_clips} distinct clips')
    return rows


def read_dev_manifest(path):
    return read_manifest(path, 300)


def dev_ground_truth(rows, manifest):
    """Select dev IDs from an all-split export without evaluating other futures."""
    seen, selected = set(), []
    dev_ids = {row['clip_id'] for row in manifest}
    for row in rows:
        clip = row['clip_id']
        if clip in seen:
            raise ValueError(f'Duplicate ground truth: {clip}')
        seen.add(clip)
        if clip in dev_ids:
            selected.append(row)
    return selected


def flag(value):
    if value in (True, 1, '1', 'True', 'true'):
        return True
    if value in (False, 0, '0', 'False', 'false'):
        return False
    raise ValueError(f'Invalid split flag: {value!r}')


def relative_improvement_ci(baseline, oracle, seed=42):
    baseline, oracle = np.asarray(baseline, dtype=float), np.asarray(oracle, dtype=float)
    if (baseline.ndim!=1 or baseline.shape!=oracle.shape or len(baseline)<2
            or not np.isfinite(baseline).all() or not np.isfinite(oracle).all()
            or np.any(baseline<0) or np.any(oracle<0)):
        raise ValueError('Expected matching nonnegative paired error arrays')
    mean=float(baseline.mean())
    if mean==0:return dict(relative_improvement=None,ci_lower=None,ci_upper=None,note='Zero baseline mean')
    indices=np.random.default_rng(seed).integers(len(baseline),size=(1000,len(baseline)))
    base=baseline[indices].mean(axis=1);bound=oracle[indices].mean(axis=1)
    result=dict(relative_improvement=float(1-oracle.mean()/mean))
    if np.any(base==0):
        return dict(result,ci_lower=None,ci_upper=None,note='Zero baseline mean in a bootstrap replicate')
    lo,hi=np.quantile(1-bound/base,[.025,.975])
    return dict(result,ci_lower=float(lo),ci_upper=float(hi),resamples=1000,confidence=.95)


def evaluate(candidates, defaults, ground_truth, manifest, seed=42, *, requested_k=None,
             failure_threshold=None):
    """Small fixtures may call this function; the CLI enforces all 300 dev IDs."""
    candidates, defaults = group_samples(candidates, requested_k=requested_k), group_samples(defaults)
    clip_ids = sorted(row['clip_id'] for row in manifest)
    if not clip_ids or len(set(clip_ids)) != len(clip_ids):
        raise ValueError('Manifest must contain distinct clips')
    if set(candidates) != set(clip_ids) or set(defaults) != set(clip_ids):
        raise ValueError('Samples must contain exactly the dev manifest clips')
    if any(len(rows) != 1 for rows in defaults.values()):
        raise ValueError('Default input must contain K=1 for every dev clip')
    candidate_settings = configuration(candidates[clip_ids[0]][0])
    default_settings = configuration(defaults[clip_ids[0]][0])
    required = ('model', 'top_p', 'frame', 'time_step_s', 't0_us',
                'model_revision_resolved', 'dataset_revision')
    for name in required:
        if candidate_settings[name] is None or default_settings[name] is None:
            raise ValueError(f'Missing alignment metadata: {name}')
    for name in required + ('attention', 'cuda_graph', 'max_generation_length',
                            'model_source', 'software_versions', 'upstream_python_source_sha256'):
        if candidate_settings[name] != default_settings[name]:
            raise ValueError(f'Default and candidate settings differ: {name}')
    if candidate_settings['frame'] != 'ego_at_t0' or candidate_settings['time_step_s'] != .1:
        raise ValueError('Expected ego_at_t0 trajectories at 0.1-second steps')
    if candidate_settings['cuda_graph'] is not False:
        raise ValueError('Week 4 evaluation requires recorded CUDA graphs off')
    if any(row['perturbation'] is not None
           for groups in (candidates, defaults) for rows in groups.values() for row in rows):
        raise ValueError('Headroom inputs must use clean images')
    if default_settings['base_seed'] != 42:
        raise ValueError('Default single-sample input must record base_seed=42')

    truth = {}
    for row in ground_truth:
        clip = row['clip_id']
        if clip in truth:
            raise ValueError(f'Duplicate ground truth: {clip}')
        xyz = np.asarray(row['trajectory'], dtype=float)
        if xyz.shape != (64, 3) or not np.isfinite(xyz).all():
            raise ValueError(f'{clip}: ground truth must be finite 64-by-3')
        for name in ('frame', 'time_step_s', 't0_us', 'dataset_revision'):
            if row.get(name) != candidate_settings[name]:
                raise ValueError(f'{clip}: ground-truth alignment differs: {name}')
        truth[clip] = xyz
    if set(truth) != set(clip_ids):
        raise ValueError('Ground truth must contain exactly the dev manifest clips')
    manifest_by_id = {row['clip_id']: row for row in manifest}
    for clip in clip_ids:
        if int(manifest_by_id[clip]['t0_us']) != candidate_settings['t0_us']:
            raise ValueError(f'{clip}: sample t0 differs from the dev manifest')

    gt = np.stack([truth[clip] for clip in clip_ids])
    k_max = requested_k if requested_k is not None else len(candidates[clip_ids[0]])
    counts = np.array([len(candidates[clip]) for clip in clip_ids])
    candidate_xyz = np.asarray([[row['trajectory'] for row in candidates[clip]]
                                + [candidates[clip][-1]['trajectory']] * (k_max - len(candidates[clip]))
                                for clip in clip_ids])
    all_metrics = trajectory_metrics(candidate_xyz.reshape(-1, 64, 3),
                                    np.repeat(gt, k_max, axis=0))
    all_metrics = {key: values.reshape(len(clip_ids), k_max)
                   for key, values in all_metrics.items()}
    default_metrics = trajectory_metrics(
        np.asarray([defaults[clip][0]['trajectory'] for clip in clip_ids]), gt)
    stop = np.array([flag(manifest_by_id[clip]['is_stop_or_deceleration']) for clip in clip_ids])
    turn = np.array([flag(manifest_by_id[clip]['is_turn_or_lane_change']) for clip in clip_ids])
    cohorts = {'all': np.ones(len(clip_ids), dtype=bool),
               'stop_or_deceleration': stop, 'turn_or_lane_change': turn,
               'neither': ~(stop | turn)}
    rng = np.random.default_rng(seed)
    curves = []
    per_clip = []
    for k in (value for value in (1, 2, 4, 8, 16, 32) if value <= k_max):
        limits = np.minimum(k, counts)
        indices = rng.integers(limits if requested_k is not None else k, size=(10, len(clip_ids)))
        eligible = np.arange(k)[None, :] < limits[:, None]
        oracle = np.argmin(np.where(eligible, all_metrics['ade_6.4s'][:, :k], np.inf), axis=1)
        random_metrics = {name: values[np.arange(len(clip_ids))[None, :], indices].mean(axis=0)
                          for name, values in all_metrics.items()}
        oracle_metrics = {name: values[np.arange(len(clip_ids)), oracle]
                          for name, values in all_metrics.items()}
        metric_oracle = {name: np.where(eligible, values[:, :k], np.inf).min(axis=1)
                         for name, values in all_metrics.items()}
        methods = {'default_single_sample': default_metrics,
                   'random_of_k_10_draws': random_metrics, 'oracle_best_of_k': oracle_metrics,
                   'oracle_per_metric_bound': metric_oracle}
        strata_results = {}
        for name, mask in cohorts.items():
            count = int(mask.sum())
            strata_results[name] = {'clips': count, 'methods': {
                method: {metric: float(values[mask].mean()) if count else None
                         for metric, values in metrics.items()}
                for method, metrics in methods.items()}}
            strata_results[name]['oracle_minus_random_ade_6.4s_95ci'] = (
                paired_bootstrap_ci(oracle_metrics['ade_6.4s'][mask],
                                    random_metrics['ade_6.4s'][mask], seed=seed)
                if count >= 2 else None)
            strata_results[name]['oracle_minus_default_ade_6.4s_95ci'] = (
                paired_bootstrap_ci(oracle_metrics['ade_6.4s'][mask],default_metrics['ade_6.4s'][mask],seed=seed)
                if count>=2 else None)
            strata_results[name]['oracle_relative_improvement_over_default_95ci'] = (
                relative_improvement_ci(default_metrics['ade_6.4s'][mask],oracle_metrics['ade_6.4s'][mask],seed=seed)
                if count>=2 else None)
        curves.append({'k': k, 'strata': strata_results})
        for index, clip in enumerate(clip_ids):
            ids = [row['sample_id'] for row in candidates[clip]]
            per_clip.append({'clip_id': clip, 'k': k,
                             'oracle_sample_id': ids[oracle[index]],
                             'random_sample_ids': [ids[draw] for draw in indices[:, index]],
                             'methods': {method: {name: float(values[index])
                                                 for name, values in metrics.items()}
                                         for method, metrics in methods.items()}})
    ade = default_metrics['ade_6.4s']
    failure = {'metric': 'default ADE@6.4s', 'comparison': 'strictly greater than threshold'}
    if failure_threshold is None:
        proposed = float(np.quantile(ade, .8))
        proposed_rate = float(np.mean(ade > proposed))
        failure.update(starting_threshold_m=2.0, starting_failure_rate=float(np.mean(ade > 2)),
                       proposed_dev_only_threshold_m=proposed, proposed_failure_rate=proposed_rate,
                       within_15_to_30_percent=.15 <= proposed_rate <= .30,
                       note='80th-percentile proposal targets 20%; tied errors may prevent the requested fraction. Requires review and freezing.')
    else:
        failure.update(frozen_threshold_m=failure_threshold,
                       failure_rate=float(np.mean(ade > failure_threshold)))
    return {'clips': len(clip_ids), 'candidate_k': k_max,
            'candidate_configuration': candidate_settings,
            'default_configuration': default_settings,
            'random_draws': 10, 'random_seed': seed,
            'oracle_criterion': ('Minimum ADE@6.4s among the first min(K, effective K) valid samples by ID.'
                                 if requested_k is not None else
                                 'Minimum ADE@6.4s among first K sample IDs; ties use lowest ID. Same selected sample is used at every horizon.'),
            'oracle_per_metric_bound_note': 'Each metric/horizon independently uses its minimum over K; these bounds can use different samples.',
            'bootstrap_note': 'Paired resampling over clips after averaging the ten fixed random draws; intervals condition on those draws.',
            'strata_note': 'Stop/deceleration and turn/lane-change groups overlap when both flags are true.',
            'clips_with_both_flags': int((stop & turn).sum()),
            'curves': curves, 'per_clip': per_clip,
            'failure_threshold': failure}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', type=Path, required=True)
    p.add_argument('--default', type=Path, required=True)
    p.add_argument('--ground-truth', type=Path, required=True,
                   help='JSONL with clip_id, trajectory, t0_us, frame, time_step_s, dataset_revision')
    p.add_argument('--dev-manifest', type=Path, default=Path('configs/splits/dev.csv'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    manifest = read_dev_manifest(a.dev_manifest)
    all_ground_truth = read_jsonl(a.ground_truth)
    selected_ground_truth = dev_ground_truth(all_ground_truth, manifest)
    result = evaluate(read_jsonl(a.samples), read_jsonl(a.default), selected_ground_truth, manifest)
    result['ground_truth_source_clips'] = len(all_ground_truth)
    result['ground_truth_evaluated_clips'] = len(selected_ground_truth)
    result['source_sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for name, path in {'samples': a.samples, 'default': a.default,
                                                  'ground_truth': a.ground_truth,
                                                  'dev_manifest': a.dev_manifest}.items()}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
