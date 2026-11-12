"""Validate run completeness and compare seeded outputs without loading a model."""
import argparse
import json
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sampling.common import validate_row


def audit(path, expected_k, expected_clips, expected_clip_ids=None):
    if type(expected_k) is not int or expected_k < 1 or type(expected_clips) is not int or expected_clips < 1:
        raise ValueError('Expected K and clip count must be positive integers')
    rows = [validate_row(json.loads(s)) for s in Path(path).read_text().splitlines() if s.strip()]
    groups = {}
    reference = None
    settings = ['model', 'temperature', 'base_seed', 'top_p', 'frame', 'time_step_s', 't0_us',
                'max_generation_length', 'attention', 'cuda_graph', 'model_source',
                'model_revision_resolved', 'dataset_revision', 'perturbation']
    for row in rows:
        key = (row['clip_id'], row['sample_id'])
        if key in groups:
            raise ValueError(f'Duplicate sample: {key}')
        observed = {name: row.get(name) for name in settings}
        if isinstance(observed['perturbation'], dict):
            observed['perturbation'] = {k: v for k, v in observed['perturbation'].items() if k != 'seed'}
        if reference is None:
            reference = observed
        elif observed != reference:
            raise ValueError('Mixed model/settings in one sample file')
        groups[key] = row
    clips = {c for c, _ in groups}
    if len(clips) != expected_clips:
        raise ValueError(f'Expected {expected_clips} clips, got {len(clips)}')
    if expected_clip_ids is not None and (len(expected_clip_ids) != expected_clips or set(expected_clip_ids) != clips):
        raise ValueError('Output clip IDs do not match the requested fixed list')
    for clip in clips:
        if {i for c, i in groups if c == clip} != set(range(expected_k)):
            raise ValueError(f'Missing/unexpected samples for {clip}')
        if len({r['seed'] for (c, _), r in groups.items() if c == clip}) != 1:
            raise ValueError(f'Inconsistent joint-sampling seed for {clip}')
        if len({r['runtime_s'] for (c, _), r in groups.items() if c == clip}) != 1:
            raise ValueError(f'Inconsistent whole-K runtime for {clip}')
        perturbations = [r['perturbation'] for (c, _), r in groups.items() if c == clip]
        if any(p != perturbations[0] for p in perturbations):
            raise ValueError(f'Inconsistent perturbation settings for {clip}')
    return groups


def compare(first, second):
    if not first or first.keys() != second.keys():
        raise ValueError('Comparison sample IDs must be nonempty and match')
    text_equal = sum(first[k]['reasoning_text'] == second[k]['reasoning_text'] for k in first)
    max_delta = max(abs(a-b) for k in first for p, q in zip(first[k]['trajectory'], second[k]['trajectory'])
                    for a, b in zip(p, q))
    fields = ['model', 'temperature', 'top_p', 'seed', 'base_seed', 'frame', 'time_step_s',
              't0_us', 'max_generation_length', 'attention', 'cuda_graph', 'model_source',
              'model_revision_resolved', 'dataset_revision', 'perturbation', 'software_versions',
              'upstream_python_source_sha256']
    changed = {name for name in fields if any(first[k].get(name) != second[k].get(name) for k in first)}
    return dict(samples=len(first), equal_reasoning_texts=text_equal,
                max_abs_xyz_delta_m=max_delta,
                exact_xyz_replay=all(first[k]['trajectory'] == second[k]['trajectory'] for k in first),
                changed_settings=sorted(changed), same_recorded_settings=not changed)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--k', required=True, type=int)
    p.add_argument('--clips', required=True, type=int)
    p.add_argument('--clip-ids-file', type=Path, help='Expected IDs, one per line')
    p.add_argument('--compare', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args(argv)
    if a.k < 1 or a.clips < 1:
        p.error('k and clips must be positive')
    ids = [s.strip() for s in a.clip_ids_file.read_text().splitlines() if s.strip()] if a.clip_ids_file else None
    groups = audit(a.input, a.k, a.clips, ids)
    result = dict(samples=len(groups), clips=a.clips, k=a.k,
        unique_reasoning_per_clip={c: len({r['reasoning_text'] for (clip, _), r in groups.items() if clip == c})
                                  for c in sorted({clip for clip, _ in groups})})
    if a.compare:
        result['comparison'] = compare(groups, audit(a.compare, a.k, a.clips, ids))
    text = json.dumps(result, indent=2, allow_nan=False)
    if a.output:
        with a.output.open('x') as f:
            f.write(text+'\n')
    print(text)

if __name__ == '__main__':
    main()
