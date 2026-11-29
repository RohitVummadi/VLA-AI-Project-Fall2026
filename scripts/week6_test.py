"""Run the frozen Week 6 evaluation with the archived development calibration."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / 'configs/final.yaml'
DEV = ROOT / 'configs/splits/dev.csv'
TEST = ROOT / 'configs/splits/test.csv'
VARIANTS = ('V0', 'V2')
CONFIG_NAMES = {
    'alpamayo1-t06': 'Alpamayo 1 T0.6',
    'alpamayo15-t06': 'Alpamayo 1.5 T0.6',
    'alpamayo15-t08': 'Alpamayo 1.5 T0.8',
}


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def load_settings():
    saved = FINAL.read_bytes()
    if (ROOT / '.git').exists():
        committed = subprocess.check_output(['git', 'show', 'HEAD:configs/final.yaml'], cwd=ROOT)
        if saved != committed:
            raise ValueError('Working settings differ from the committed freeze')
    elif hashlib.sha256(saved).hexdigest() != os.environ.get('WEEK6_SETTINGS_SHA256'):
        raise ValueError('Set WEEK6_SETTINGS_SHA256 to the settings hash from the freeze receipt')
    config = json.loads(saved)
    timestamp = datetime.fromisoformat(config['freeze_time_utc'].replace('Z', '+00:00'))
    if (config['status'] != 'frozen' or timestamp.utcoffset() is None
            or timestamp.utcoffset().total_seconds() != 0 or len(config['freeze_commit']) != 40
            or config['selector'] != {'primary': 'V0', 'text_comparison': 'V2', 'fallback_enabled': False}
            or config['parser']['version'] != 'v4' or config['extractor']['version'] != 'v1'):
        raise ValueError('Expected approved Week 6 settings and a recorded UTC freeze')
    for name, sha in config['file_sha256'].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f'File differs from the freeze: {name}')
    return config


def test_manifest(settings):
    from eval.headroom import read_manifest

    rows = read_manifest(TEST, 1000)
    if any(int(row['t0_us']) != settings['inference']['t0_us'] for row in rows):
        raise ValueError('Test manifest timestamps differ from frozen inference')
    return rows


def sampling_tasks(settings):
    tasks = {}
    for name, model in settings['configurations'].items():
        default = {key: model[key] for key in ('model', 'checkpoint', 'revision')}
        default.update(k=1, temperature=model['default_temperature'])
        if model['default_run'] in tasks and tasks[model['default_run']] != default:
            raise ValueError('Configurations sharing a default must have identical default settings')
        tasks.setdefault(model['default_run'], default)
        tasks[name] = model
    return tasks


def sample_options(settings, run):
    return {
        'model': run['model'],
        'model_revision': run['revision'],
        'dataset_revision': settings['dataset_revision'],
        'k': run['k'],
        'temperature': run['temperature'],
        'top_p': settings['inference']['top_p'],
        'seed': settings['inference']['base_seed'],
        't0_us': settings['inference']['t0_us'],
        'attention': settings['inference']['attention'],
        'max_generation_length': settings['inference']['max_generation_length'],
    }


def sample(settings, run, output, cache):
    rows = test_manifest(settings)
    output.mkdir(parents=True, exist_ok=False)
    ids = output / 'clip_ids.txt'
    ids.write_text('\n'.join(row['clip_id'] for row in rows) + '\n')
    options = sample_options(settings, run)
    command = [sys.executable, '-m', 'sampling.sample', '--week5-redraw', '--continue-on-error',
               '--decoded-cache-dir', str(cache), '--clip-ids-file', str(ids),
               '--output', str(output / 'samples.jsonl')]
    for name, value in options.items():
        command.extend(('--' + name.replace('_', '-'), str(value)))
    save_json(output / 'settings.json', dict(frozen_settings_sha256=digest(FINAL), options=options))
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def columns(signals):
    import numpy as np

    return np.column_stack((signals['trajectory_spread'], signals['mean_agreement']))


def calibrate(results):
    import numpy as np
    from eval.confidence import load_failure_threshold
    from eval.headroom import read_dev_manifest
    from eval.week5_confidence import failure_signals, fit_combined

    dev_ids = {row['clip_id'] for row in read_dev_manifest(DEV)}
    threshold = load_failure_threshold(ROOT / 'configs/failure_threshold.json')
    summary = load_json(ROOT / 'submission/week5/results/dev_rescore_summary.json')
    calibration = dict(dev_manifest_sha256=digest(DEV), failure_threshold_m=threshold, models={})
    for name, label in CONFIG_NAMES.items():
        recorded = summary['configs'][label]['v1']
        path = results / recorded['result_file']
        if digest(path) != recorded['result_sha256']:
            raise ValueError(f'Development evaluation differs from the recorded rescore: {path}')
        evaluation = load_json(path)
        rows = evaluation['per_clip']
        ids = [row['clip_id'] for row in rows]
        if len(ids) != len(dev_ids) or set(ids) != dev_ids or evaluation['source_sha256']['manifest'] != digest(DEV):
            raise ValueError(f'Calibration requires the fixed 300 development clips: {path}')
        train = np.array_split(np.random.default_rng(42).permutation(len(rows)), 2)[0]
        model = dict(source_sha256=recorded['result_sha256'], train_clip_ids=[ids[i] for i in train],
                     coefficients={})
        for variant in VARIANTS:
            failed, signals = failure_signals(rows, variant, threshold)
            model['coefficients'][variant] = (
                fit_combined(columns(signals)[train], failed[train])
                if len(np.unique(failed[train])) == 2 else None)
        calibration['models'][name] = model
    return calibration


def test_confidence(rows, model_fit, threshold):
    from eval.week5_confidence import apply_combined, compare, failure_signals

    if {row['clip_id'] for row in rows}.intersection(model_fit['train_clip_ids']):
        raise ValueError('Test clips must be disjoint from the calibration clips')
    result = {}
    for variant in VARIANTS:
        failed, signals = failure_signals(rows, variant, threshold)
        fit = model_fit['coefficients'][variant]
        if fit is not None:
            signals['combined_logistic'] = apply_combined(fit, columns(signals))
        result[variant] = dict(failures=int(failed.sum()), failure_rate=float(failed.mean()),
                               signals=compare(failed, signals))
    return result


def checked_run(path, settings, run, rows):
    from eval.headroom import read_jsonl

    expected_ids = [row['clip_id'] for row in rows]
    options = sample_options(settings, run)
    saved = load_json(path / 'settings.json')
    samples = path / 'samples.jsonl'
    record = load_json(samples.with_suffix('.run.json'))
    actual = record['settings']
    if (saved != dict(frozen_settings_sha256=digest(FINAL), options=options)
            or any(actual.get(key) != value for key, value in options.items())
            or actual.get('cuda_graph') is not False or actual.get('week5_redraw') is not True
            or actual.get('perturbation') is not None
            or record['model_revision_resolved'] != run['revision']
            or record['dataset_revision'] != settings['dataset_revision']
            or record['clip_ids'] != expected_ids or record['requested_clips'] != len(rows)
            or record['status'] not in ('complete', 'failed') or 'error_type' in record
            or not record.get('finished_utc')
            or datetime.fromisoformat(record['started_utc'])
            < datetime.fromisoformat(settings['freeze_time_utc'].replace('Z', '+00:00'))):
        raise ValueError(f'Run does not match frozen settings or did not finish: {path}')
    metrics = read_jsonl(samples.with_suffix('.metrics.jsonl'))
    errors = read_jsonl(samples.with_suffix('.errors.jsonl'))
    predictions = read_jsonl(samples)
    successful = {row['clip_id'] for row in metrics}
    failed = {row['clip_id'] for row in errors}
    effective = Counter(row['clip_id'] for row in predictions)
    k = run['k']
    if (successful & failed or successful | failed != set(expected_ids)
            or not effective.keys() <= successful
            or len(successful) != len(metrics) or len(failed) != len(errors)
            or record['successful_clips'] != len(metrics) or record['failures'] != len(errors)
            or any(row['k'] != k or row['k_eff'] != effective[row['clip_id']]
                   or not 0 <= row['k_eff'] <= k or not 0 <= row['raw_malformed'] <= k
                   for row in metrics)
            or any(row['model'] != run['checkpoint']
                   or row['model_revision_resolved'] != run['revision']
                   or row['dataset_revision'] != settings['dataset_revision']
                   or row['temperature'] != run['temperature']
                   or row['base_seed'] != options['seed'] or row['top_p'] != options['top_p']
                   or row['t0_us'] != options['t0_us'] or row['cuda_graph'] is not False
                   or row['attention'] != options['attention']
                   or row['max_generation_length'] != options['max_generation_length']
                   or row['perturbation'] is not None for row in predictions)):
        raise ValueError(f'Run metrics, samples, and errors do not account for the manifest: {path}')
    raw_slots = len(metrics) * k
    malformed = sum(row['raw_malformed'] for row in metrics)
    coverage = dict(requested_clips=len(rows), processed_clips=len(metrics), errors=len(errors),
                    effective_k_distribution=dict(sorted(Counter(effective[clip] for clip in expected_ids).items())),
                    raw_slots=raw_slots, raw_malformed_slots=malformed,
                    raw_malformed_rate=malformed / raw_slots if raw_slots else None,
                    samples_sha256=digest(samples), run_sha256=digest(samples.with_suffix('.run.json')))
    return predictions, coverage


def score(settings, name, run_root, ground_truth):
    import numpy as np
    from eval.headroom import dev_ground_truth, read_jsonl
    from eval.selection_results import evaluate_selections
    from parsing.intent_v4 import parse_intent

    rows = test_manifest(settings)
    actual_sha = digest(ground_truth)
    if actual_sha != settings['ground_truth_sha256']:
        raise ValueError('Aligned ground truth differs from the archived frozen export')
    model = settings['configurations'][name]
    tasks = sampling_tasks(settings)
    samples, candidate_coverage = checked_run(run_root / name, settings, model, rows)
    defaults, default_coverage = checked_run(run_root / model['default_run'], settings,
                                             tasks[model['default_run']], rows)
    truth = dev_ground_truth(read_jsonl(ground_truth), rows)
    threshold = settings['failure_threshold_m']
    result = evaluate_selections(samples, defaults, truth, rows, parse_intent, threshold,
                                 requested_k=16, week5=True, highway_agreement=True, frozen_test=True)
    calibration = load_json(ROOT / settings['confidence_calibration'])
    if (calibration['failure_threshold_m'] != threshold
            or calibration['dev_manifest_sha256'] != digest(DEV)):
        raise ValueError('Confidence calibration differs from the frozen threshold or development split')
    result['confidence'] = test_confidence(result['per_clip'], calibration['models'][name], threshold)
    end = result['headroom']['curves'][-1]['strata']['all']['methods']
    baselines = ['default_single_sample', 'random_of_k_10_draws', 'oracle_best_of_k']
    # The random baseline's per-clip ADE is the mean of its ten seeded draws.
    full_k = [row['methods'] for row in result['headroom']['per_clip'] if row['k'] == 16]
    result['table'] = {
        method: {**end[method], 'failure_rate': float(np.mean([r[method]['ade_6.4s'] > threshold for r in full_k]))}
        for method in baselines
    }
    for variant, metrics in result['selection_metrics'].items():
        result['table'][variant] = {**metrics, 'failure_rate': result['confidence'][variant]['failure_rate']}
    result.update(model=name, manifest_sha256=digest(TEST), ground_truth_sha256=actual_sha,
                  freeze_commit=settings['freeze_commit'], frozen_settings_sha256=digest(FINAL),
                  candidate_run=candidate_coverage, default_run=default_coverage)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode', required=True)
    calibrator = modes.add_parser('calibrate')
    calibrator.add_argument('dev_results', type=Path)
    calibrator.add_argument('output', type=Path)
    modes.add_parser('check')
    tasks = modes.add_parser('task')
    tasks.add_argument('index', type=int)
    sampler = modes.add_parser('sample')
    sampler.add_argument('name')
    sampler.add_argument('run_root', type=Path)
    sampler.add_argument('cache', type=Path)
    scorer = modes.add_parser('score')
    scorer.add_argument('name', choices=CONFIG_NAMES)
    scorer.add_argument('run_root', type=Path)
    scorer.add_argument('ground_truth', type=Path)
    scorer.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.mode == 'calibrate':
        save_json(args.output, calibrate(args.dev_results))
        return
    settings = load_settings()
    runs = sampling_tasks(settings)
    if args.mode == 'check':
        print(f'{len(test_manifest(settings))} fixed test clips; {len(runs)} sampling tasks')
        print('\n'.join(runs))
    elif args.mode == 'task':
        if not 0 <= args.index < len(runs):
            cli.error('Invalid sampling task index')
        name = list(runs)[args.index]
        print(name, runs[name]['model'])
    elif args.mode == 'sample':
        raise SystemExit(sample(settings, runs[args.name], args.run_root / args.name, args.cache))
    else:
        if args.output.exists():
            cli.error('Choose a new result path')
        save_json(args.output, score(settings, args.name, args.run_root, args.ground_truth))


if __name__ == '__main__':
    main()
