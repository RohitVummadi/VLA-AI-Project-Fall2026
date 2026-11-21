"""Extract motion intents from saved dev predictions using recorded current speed."""

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path

from eval.headroom import dev_ground_truth, read_dev_manifest, read_jsonl
from selection.cors import group_samples
from selection.traj_intent import extract_traj_intent


def label_samples(rows, ground_truth, extractor=extract_traj_intent):
    groups = group_samples(rows)
    truth = {}
    for row in ground_truth:
        if row['clip_id'] in truth:
            raise ValueError(f"Duplicate ground truth: {row['clip_id']}")
        truth[row['clip_id']] = row
    labels = []
    for clip, samples in sorted(groups.items()):
        if clip not in truth:
            raise ValueError(f'{clip}: missing current-speed record')
        record = truth[clip]
        speed = record.get('current_speed')
        if type(speed) not in (int, float) or not math.isfinite(speed) or speed < 0:
            raise ValueError(f'{clip}: current_speed must be finite and nonnegative')
        for name in ('frame', 'time_step_s', 't0_us', 'dataset_revision'):
            if samples[0].get(name) is None or samples[0].get(name) != record.get(name):
                raise ValueError(f'{clip}: current-speed provenance differs: {name}')
        if record['frame'] != 'ego_at_t0' or record['time_step_s'] != .1:
            raise ValueError('Expected ego_at_t0 trajectories at 0.1-second steps')
        for row in samples:
            label = extractor(row['trajectory'], speed)
            labels.append(dict(label, clip_id=clip, sample_id=row['sample_id']))
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', type=Path, required=True)
    p.add_argument('--ground-truth', type=Path, required=True)
    p.add_argument('--dev-manifest', type=Path, default=Path('configs/splits/dev.csv'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    manifest = read_dev_manifest(a.dev_manifest)
    rows = read_jsonl(a.samples)
    dev_ids = {row['clip_id'] for row in manifest}
    if any(row['clip_id'] not in dev_ids for row in rows):
        raise ValueError('Motion extraction accepts dev sample IDs only')
    ground_truth = dev_ground_truth(read_jsonl(a.ground_truth), manifest)
    labels = label_samples(rows, ground_truth)
    provenance = {'samples_sha256': hashlib.sha256(a.samples.read_bytes()).hexdigest(),
                  'ground_truth_sha256': hashlib.sha256(a.ground_truth.read_bytes()).hexdigest(),
                  'extractor_source_sha256': hashlib.sha256(
                      Path(inspect.getfile(extract_traj_intent)).read_bytes()).hexdigest()}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as output:
        for label in labels:
            output.write(json.dumps(dict(label, **provenance), allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
