"""Recalculate bounded Week 4 diagnostics without changing historical evaluations."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from eval.headroom import read_dev_manifest, read_jsonl
from eval.week4_perturbation import compare
from sampling.audit import audit
from sampling.benchmark import load_observations
from sampling.diversity import summarize
from scripts.build_annotation_batch import annotation_source
from selection.agreement import agreement_score
from selection.traj_intent import extract_traj_intent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baseline_rates(rows, truth, parser):
    groups = audit_rows(rows, 1)
    results = []
    for clip, samples in sorted(groups.items()):
        row = samples[0]
        gt = truth[clip]
        for field in ('frame', 'time_step_s', 't0_us', 'dataset_revision'):
            if row.get(field) != gt.get(field):
                raise ValueError(f'{clip}: ground-truth alignment differs: {field}')
        speed = gt.get('current_speed')
        if type(speed) not in (int, float) or not np.isfinite(speed) or speed < 0:
            raise ValueError('Recorded current speed must be finite and nonnegative')
        text = parser(row['reasoning_text'])
        motion = extract_traj_intent(row['trajectory'], speed)
        results.append(dict(clip_id=clip, text_intent=text, motion_intent={f: motion[f] for f in ('long', 'lat')},
                            field_agreement=agreement_score(text, motion),
                            says_stop=text['long'] == 'STOP',
                            non_stop_motion=text['long'] == 'STOP' and motion['long'] != 'STOP'))
    stops = sum(r['says_stop'] for r in results)
    moving = sum(r['non_stop_motion'] for r in results)
    return dict(valid_clips=len(results), mean_field_agreement=float(np.mean([r['field_agreement'] for r in results])),
                stop_text_clips=stops, non_stop_motion_clips=moving,
                says_stop_but_moves_rate=moving / stops if stops else None, per_clip=results)


def audit_rows(rows, k):
    from selection.cors import group_samples
    groups = group_samples(rows)
    if any(len(samples) != k for samples in groups.values()):
        raise ValueError(f'Expected complete K={k} groups')
    return groups


def diversity(rows, parser, k=16):
    audit_rows(rows, k)
    result = summarize(rows, parser)
    count = sum(r['distinct_parsed_intents'] >= 2 for r in result['per_clip'])
    result.update(clips_with_two_or_more_intents=count,
                  fraction_clips_with_two_or_more_parsed_intents=count / result['clips'])
    return result


def perturbation_subset(clean, corrupt, clips, condition, parser_spec):
    """Exclude entire recovered clips; retain the strict full-run CLI unchanged."""
    excluded = set()
    for path in (clean, corrupt):
        run, measurements = load_observations(path, 8)
        if set(run['clip_ids']) != set(clips) or len(run['clip_ids']) != len(clips):
            raise ValueError('Perturbation run does not match the fixed clip manifest')
        excluded.update(m['clip_id'] for m in measurements if m.get('k8_retry_calls', 0) > 0)
        malformed = path.with_suffix('.malformed.jsonl')
        if malformed.exists():
            excluded.update(r['clip_id'] for r in read_jsonl(malformed))
    if not excluded.issubset(clips):
        raise ValueError('Recovery evidence contains an unexpected clip')
    kept = [clip for clip in clips if clip not in excluded]
    if not kept:
        raise ValueError('No untouched paired clips remain')
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for label, path in [('clean', clean), (condition, corrupt)]:
            rows = read_jsonl(path)
            audit(path, 8, len(clips), clips)
            filtered = Path(directory) / (label + '.jsonl')
            filtered.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['clip_id'] in kept))
            paths.append(filtered)
        result = compare(*paths, kept, condition=condition, parser_spec=parser_spec)
    result.update(requested_clips=len(clips), excluded_clip_ids=sorted(excluded),
                  scope='untouched_subset_NOT_full_20' if excluded else 'complete_untouched_20',
                  source_sha256={str(p): digest(p) for p in (clean, corrupt)},
                  majority_tied_clips=sum(r['majority_changed'] is None for r in result['per_clip']))
    # Temporary subsets are not durable source artifacts; record original-file hashes instead.
    result.pop('input_sha256')
    return result


def analyze(run_dir, ground_truth, output, model1_default=None):
    root = Path('submission/week4')
    reference = root / 'annotation/isaac_primary_reference'
    record = json.loads((reference / 'reference_score.json').read_text())
    parser_path = reference / 'source/intent_v3.py'
    if digest(parser_path) != record['parser_sha256']:
        raise ValueError('Preserved Isaac parser hash changed')
    spec = importlib.util.spec_from_file_location('isaac_saved_reference', parser_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # compare() imports module:function; register only this verified immutable snapshot.
    import sys
    sys.modules[spec.name] = module
    parser = module.parse_intent
    manifest = {r['clip_id']: r for r in read_dev_manifest('configs/splits/dev.csv')}
    dev = set(manifest)
    gt_rows = [r for r in read_jsonl(ground_truth) if r['clip_id'] in dev]
    truth = {r['clip_id']: r for r in gt_rows}
    if set(truth) != dev or len(gt_rows) != len(dev):
        raise ValueError('Ground truth must cover the fixed dev split')
    expected = {}
    for filename in ('model1_k1_baseline_summary.json',):
        expected.update(json.loads((root / 'report-inputs' / filename).read_text())['source_sha256'])
    expected.update(json.loads((root / 'evaluation/final_raw_archive_receipt.json').read_text())['source_files'])
    for name, saved in json.loads((root / 'report-inputs/run_records.json').read_text()).items():
        expected[name] = saved['record_sha256']
    for path in (root / 'report-inputs').glob('recovery_*_diagnostic.json'):
        saved = json.loads(path.read_text())
        expected['model15/' + path.stem.removeprefix('recovery_').removesuffix('_diagnostic') + '.jsonl'] = saved['input_sha256']
    expected = {k.removeprefix('/scratch/rvummad/week4-gpu/19752142/'): v for k, v in expected.items()}
    sources = {}
    def checked(path, key):
        files = [path, *[path.with_suffix(s) for s in ('.run.json', '.metrics.jsonl', '.errors.jsonl')]]
        malformed = path.with_suffix('.malformed.jsonl')
        if malformed.exists():
            files.append(malformed)
        for p in files:
            value = digest(p)
            source_key = key.removesuffix('.jsonl') + p.name.removeprefix(path.stem) if p != path else key
            if source_key in expected and value != expected[source_key]:
                raise ValueError(f'Source hash mismatch: {source_key}')
            sources[source_key] = dict(sha256=value, matches_archived_hash=source_key in expected)
    def aligned(rows, model, temperature):
        model_name = 'nvidia/Alpamayo-R1-10B' if model == 'model1' else 'nvidia/Alpamayo-1.5-10B'
        for row in rows:
            if (row['model'] != model_name or row['temperature'] != temperature
                    or row.get('base_seed') != 42 or row.get('top_p') != .98
                    or row.get('cuda_graph') is not False or row.get('perturbation') is not None
                    or row.get('t0_us') != int(manifest[row['clip_id']]['t0_us'])):
                raise ValueError('Saved clean sampling settings do not match the requested configuration')
    gt_expected = digest(ground_truth)
    dev_copy = json.loads((root / 'report-inputs/extractor_threshold_evaluation_impact.json').read_text())['source_sha256']['ground_truth']
    if gt_expected not in (expected['/scratch/rvummad/week4-aligned-ground-truth/ground_truth.jsonl'], dev_copy):
        raise ValueError('Ground truth source hash mismatch')
    result = dict(parser_sha256=record['parser_sha256'], parser_validation='provisional_single_reference',
                  extractor_sha256=digest('selection/traj_intent.py'), ground_truth_sha256=gt_expected,
                  analysis_source_sha256={name: digest(name) for name in (
                      'scripts/saved_week4_diagnostics.py', 'selection/agreement.py',
                      'sampling/diversity.py', 'eval/week4_perturbation.py',
                      'scripts/build_annotation_batch.py')},
                  baselines={}, diversity={}, perturbations={}, pending=[], source_files=sources,
                  new_gpu_runs=0, full_dev_go_no_go_established=False)
    for model in ('model1', 'model15'):
        path = model1_default if model == 'model1' and model1_default else run_dir / model / 'k1_t06.jsonl'
        if not path.exists():
            result['pending'].append(model + ' baseline: saved raw files unavailable'); continue
        checked(path, model + '/k1_t06.jsonl')
        rows, run = annotation_source(path, dev)
        aligned(rows, model, .6)
        if run['settings']['k'] != 1 or run['settings']['temperature'] != .6 or run['settings']['seed'] != 42:
            raise ValueError('Expected K1/T0.6/seed42 baseline')
        result['baselines'][model] = dict(baseline_rates(rows, truth, parser), requested_clips=300,
                                           failed_clips=run['failures'], source_run_status=run['status'])
    for name in ('k16_t06', 'k16_t08', 'k16_t10'):
        path = run_dir / 'model15' / (name + '.jsonl')
        if not path.exists():
            result['pending'].append(name + ' diversity: saved raw files unavailable'); continue
        checked(path, 'model15/' + path.name)
        rows, run = annotation_source(path, dev)
        aligned(rows, 'model15', {'k16_t06': .6, 'k16_t08': .8, 'k16_t10': 1.}[name])
        result['diversity'][name] = dict(diversity(rows, parser), requested_clips=300,
                                         failed_clips=run['failures'], scope='conditional_valid_groups_NOT_full_dev')
    clips = Path('configs/week4_20_clips.txt').read_text().split()
    for condition in ('gaussian_noise', 'darkening', 'fog'):
        clean, corrupt = run_dir / 'clean.jsonl', run_dir / (condition + '.jsonl')
        if not clean.exists() or not corrupt.exists():
            result['pending'].append(condition + ': saved raw files unavailable'); continue
        for path in (clean, corrupt):
            checked(path, path.name)
        result['perturbations'][condition] = perturbation_subset(clean, corrupt, clips, condition, spec.name + ':parse_intent')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--ground-truth', required=True, type=Path)
    p.add_argument('--model1-default', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    analyze(a.run_dir, a.ground_truth, a.output, a.model1_default)
