"""Fresh-process K sweeps with completeness checks and per-clip timing summaries."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sampling.common import summarize
from sampling.audit import audit


def load_observations(path, k):
    """Reject partial runs, stale sidecars, duplicate metrics, and unmatched samples."""
    run = json.loads(path.with_suffix('.run.json').read_text())
    clips = run['clip_ids']
    if not clips or len(set(clips)) != len(clips):
        raise ValueError(f'Invalid clip list in {path}')
    if run.get('status') != 'complete' or run.get('failures') != 0 or run.get('successful_clips') != len(clips):
        raise ValueError(f'Incomplete run: {path}')
    if run['settings']['k'] != k:
        raise ValueError(f'Run settings have the wrong K: {path}')
    if path.with_suffix('.errors.jsonl').read_text().strip():
        raise ValueError(f'Nonempty errors sidecar: {path}')
    samples = audit(path, k, len(clips), expected_clip_ids=clips)
    measurements = [json.loads(s) for s in path.with_suffix('.metrics.jsonl').read_text().splitlines() if s.strip()]
    if len(measurements) != len(clips) or {m['clip_id'] for m in measurements} != set(clips):
        raise ValueError(f'Missing or duplicate clip metrics: {path}')
    for m in measurements:
        if m['k'] != k:
            raise ValueError(f'Wrong K metric: {path}')
        for i in range(k):
            sample = samples[(m['clip_id'], i)]
            if sample['runtime_s'] != m['inference_s'] or sample['seed'] != m['seed']:
                raise ValueError(f'Metric does not match sample: {path}')
    return run, measurements


def comparable_settings(run):
    ignored = {'output', 'k'}
    return dict(settings={k: v for k, v in run['settings'].items() if k not in ignored},
                clip_ids=run['clip_ids'], model_revision=run.get('model_revision_resolved'),
                dataset_revision=run.get('dataset_revision'), gpu=run.get('gpu'),
                torch_version=run.get('torch_version'), cuda_version=run.get('cuda_version'),
                software_versions=run.get('software_versions'),
                sampling_source_sha256=run.get('sampling_python_source_sha256'),
                upstream_source_sha256=run.get('upstream_python_source_sha256'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--ks', type=int, nargs='+', default=[1, 4, 8, 16])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--aggregate-only', action='store_true')
    a, extra = p.parse_known_args(argv)
    if extra and extra[0] == '--':
        extra = extra[1:]
    if a.repeats < 1 or any(k < 1 for k in a.ks) or len(set(a.ks)) != len(a.ks):
        p.error('K and repeats must be positive; K values must be unique')
    controlled = {'--output', '--k', '-K', '--warmup'}
    if any(x.split('=', 1)[0] in controlled or x.startswith('-K') for x in extra):
        p.error('benchmark controls output, K and warmup')
    a.output_dir = a.output_dir.expanduser().resolve()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if not a.aggregate_only:
        for k in a.ks:
            for repeat in range(a.repeats):
                stem = a.output_dir / f'k{k}_r{repeat}.jsonl'
                if any(stem.with_suffix(suffix).exists() for suffix in
                       ['.jsonl', '.metrics.jsonl', '.errors.jsonl', '.run.json']):
                    raise FileExistsError('Benchmark run artifacts already exist; use a fresh directory')
        for k in a.ks:
            for repeat in range(a.repeats):
                subprocess.run([sys.executable, '-m', 'sampling.sample', *extra,
                    '--k', str(k), '--warmup', '1', '--output',
                    str(a.output_dir / f'k{k}_r{repeat}.jsonl')], check=True,
                    cwd=Path(__file__).resolve().parents[1])
    summaries, reference = [], None
    for k in a.ks:
        measurements = []
        for repeat in range(a.repeats):
            path = a.output_dir / f'k{k}_r{repeat}.jsonl'
            run, rows = load_observations(path, k)
            settings = comparable_settings(run)
            if reference is None:
                reference = settings
            elif settings != reference:
                raise ValueError(f'Benchmark inputs, settings or environment changed: {path}')
            measurements.extend(rows)
        summaries.append(dict(k=k, repeats=a.repeats, clips_per_repeat=len(run['clip_ids']),
                              **summarize(measurements)))
    (a.output_dir / 'summary.json').write_text(json.dumps(summaries, indent=2, allow_nan=False))
    with (a.output_dir / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return 0

if __name__ == '__main__':
    sys.exit(main())
