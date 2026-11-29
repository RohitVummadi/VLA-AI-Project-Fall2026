"""Compare both trajectory extractors on dev and prepare 20 review cases."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random

from eval.headroom import read_dev_manifest
from selection.traj_intent import extract_traj_intent as extract_v1
from selection.traj_intent_week5 import extract_traj_intent as extract_v2


def render(cases, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import physical_ai_av
    from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset

    interface = physical_ai_av.PhysicalAIAVDatasetInterface(revision=cases[0]['dataset_revision'])
    destination.mkdir(exist_ok=False)
    for row in cases:
        data = load_physical_aiavdataset(row['clip_id'], t0_us=row['t0_us'], avdi=interface)
        camera = data['camera_indices'].tolist().index(1)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(data['image_frames'][camera, -1].permute(1, 2, 0).cpu().numpy())
        axes[0].axis('off')
        xy = list(zip(*row['trajectory']))
        axes[1].plot(xy[0], xy[1])
        axes[1].set(xlabel='Forward (m)', ylabel='Lateral (m)', aspect='equal')
        axes[1].grid()
        fig.suptitle(f"{row['case_id']}   v1: {row['v1_long']} / {row['v1_lat']}   v2: {row['v2_long']} / {row['v2_lat']}")
        fig.tight_layout()
        fig.savefig(destination / f"{row['case_id']}.png", dpi=150)
        plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ground-truth', type=Path)
    cli.add_argument('--samples', type=Path, nargs='*', default=[])
    cli.add_argument('--output-dir', type=Path, required=True)
    cli.add_argument('--render-cases', type=Path, help='Render front-camera sheets for a prepared reviews JSON')
    args = cli.parse_args()
    if args.render_cases:
        render(json.loads(args.render_cases.read_text()), args.output_dir)
        return
    if args.ground_truth is None:
        cli.error('--ground-truth is required to prepare labels')
    dev = {row['clip_id'] for row in read_dev_manifest(Path('configs/splits/dev.csv'))}
    with args.ground_truth.open() as source:
        truth = {row['clip_id']: row for row in map(json.loads, source) if row['clip_id'] in dev}
    if set(truth) != dev:
        raise ValueError('Ground truth must cover all 300 dev clips')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cases, counts = [], {}
    with (args.output_dir / 'labels.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'source', 'clip_id', 'sample_id', 'v1_long', 'v2_long', 'v1_lat', 'v2_lat'])
        writer.writeheader()
        for path in (None, *args.samples):
            source_name = str(path) if path else 'ground_truth'
            counts[source_name] = Counter()
            if path:
                with path.open() as source:
                    rows = list(map(json.loads, source))
            else:
                rows = list(truth.values())
            seen = set()
            for row in rows:
                clip, sample_id = row['clip_id'], row.get('sample_id')
                if clip not in truth or (clip, sample_id) in seen:
                    raise ValueError('Unexpected clip or duplicate sample')
                seen.add((clip, sample_id))
                speed = truth[clip]['current_speed']
                trajectory = row['trajectory']
                first, second = extract_v1(trajectory, speed), extract_v2(trajectory, speed)
                labels = dict(source=source_name, clip_id=clip, sample_id=sample_id,
                              v1_long=first['long'], v2_long=second['long'], v1_lat=first['lat'], v2_lat=second['lat'])
                writer.writerow(labels)
                long_changed = first['long'] != second['long']
                lat_changed = first['lat'] != second['lat']
                counts[source_name].update(total=1, long_changed=int(long_changed),
                                           lat_changed=int(lat_changed), any_changed=int(long_changed or lat_changed))
                if long_changed or lat_changed:
                    cases.append(dict(labels, trajectory=trajectory, t0_us=truth[clip]['t0_us'],
                                      dataset_revision=truth[clip]['dataset_revision']))
    random.Random(42).shuffle(cases)
    cases.sort(key=lambda row: row['v1_lat'] == row['v2_lat'])
    selected = {}
    for row in cases:
        selected.setdefault(row['clip_id'], row)
        if len(selected) == 20:
            break
    reviews = [dict(row, case_id=f'E{index:02d}') for index, row in enumerate(selected.values(), 1)]
    (args.output_dir / 'review_cases.json').write_text(json.dumps(reviews, indent=2) + '\n')
    for reviewer in ('adeniyi', 'owen'):
        with (args.output_dir / f'{reviewer}.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['case_id', 'judgment', 'name', 'date', 'notes'])
            writer.writeheader()
            writer.writerows({'case_id': row['case_id']} for row in reviews)
    (args.output_dir / 'summary.json').write_text(json.dumps(dict(review_cases=len(reviews), counts=counts), indent=2) + '\n')
    print(f'Prepared {len(reviews)} changed clips and {sum(c["total"] for c in counts.values())} label comparisons')


if __name__ == '__main__':
    main()
