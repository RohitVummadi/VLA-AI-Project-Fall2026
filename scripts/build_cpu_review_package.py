"""Render the fixed 20 dev clips and five realigned overlap cases on CPU."""
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd
import physical_ai_av
from PIL import Image, ImageOps, ImageDraw

from eval.collision import overlaps_many, trajectory_headings
from scripts.review_gt_collisions import sat_margin
from selection.traj_intent import extract_traj_intent
from scripts.review_sheet import write_preserving_reviews

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'submission/week4/student-b/cpu_realignment_20261121'
SOURCE = ROOT / 'data/week4/realigned_dev_20261121'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contact_sheet(paths, output, columns=4):
    w, h = 440, 330
    sheet = Image.new('RGB', (w*columns, h*((len(paths)+columns-1)//columns)), 'white')
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            thumb = ImageOps.contain(image.convert('RGB'), (w-8, h-24))
        x, y = (i % columns)*w, (i//columns)*h
        sheet.paste(thumb, (x, y))
        ImageDraw.Draw(sheet).text((x+5, y+h-20), path.stem[:36], fill='black')
    sheet.save(output)


def camera_frames(avdi, clip, timestamps):
    # Read only the front-wide camera, with the SDK's closest-before policy.
    for attempt in range(3):
        reader = None
        try:
            reader = avdi.get_clip_feature(clip, 'camera_front_wide_120fov', maybe_stream=True)
            images, actual = reader.decode_images_from_timestamps(np.asarray(timestamps, dtype=np.int64))
            delta = np.asarray(timestamps)-actual
            if np.any(delta < 0) or np.any(delta > 100_000):
                raise ValueError('Camera frame differs from requested timestamp by more than 100ms')
            return images, actual
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
        finally:
            if reader is not None:
                reader.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in ('extractor_plots', 'overlaps', 'evidence', 'source'):
        (OUT/folder).mkdir(exist_ok=True)
    revision = (ROOT/'configs/dataset_revision.txt').read_text().strip()
    rows = {r['clip_id']: r for r in map(json.loads, (SOURCE/'ground_truth.jsonl').open())}
    ids = (ROOT/'configs/week4_20_clips.txt').read_text().split()
    assert len(ids) == len(set(ids)) == 20 and set(ids) <= rows.keys()
    assert len(rows) == 300 and all(r['dataset_revision'] == revision for r in rows.values())
    sanity = json.loads((SOURCE/'sanity_report.json').read_text())
    assert digest(SOURCE/'ground_truth.jsonl') == sanity['ground_truth_sha256']
    for name in ('sanity_report.json', 'status.json'):
        shutil.copy2(SOURCE/name, OUT/name)
    with (SOURCE/'ground_truth.jsonl').open('rb') as src, (OUT/'aligned_dev_ground_truth.jsonl.gz').open('wb') as dst:
        with gzip.GzipFile(fileobj=dst, mode='wb', mtime=0, filename='') as compressed:
            shutil.copyfileobj(src, compressed)
    shutil.copy2(ROOT/'configs/week4_20_clips.txt', OUT/'extractor_cases.txt')
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface(revision=revision)
    records = []
    for number, clip in enumerate(ids, 1):
        row = rows[clip]
        result = extract_traj_intent(row['trajectory'], row['current_speed'])
        assert (result['long'], result['lat']) == (row['long'], row['lat'])
        name = f'{number:02d}_{clip}.png'
        metadata = OUT/'extractor_plots'/f'{clip}.json'
        if metadata.exists() and (OUT/'extractor_plots'/name).exists():
            records.append(json.loads(metadata.read_text()))
            continue
        images, actual = camera_frames(avdi, clip, [row['t0_us']])
        xyz = np.asarray(row['trajectory'])
        times = np.arange(1, 65)/10
        speed = np.linalg.norm(np.diff(np.vstack((np.zeros((1, 3)), xyz)), axis=0)[:, :2], axis=1)*10
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        axes[0, 0].imshow(images[0]); axes[0, 0].axis('off')
        axes[0, 0].set_title(f'Front wide: {int(actual[0])/1e6:.3f}s (target {row["t0_us"]/1e6:.3f}s)')
        axes[0, 1].plot(xyz[:, 0], xyz[:, 1]); axes[0, 1].plot(0, 0, 'ko')
        axes[0, 1].set(xlabel='Forward x (m)', ylabel='Left y (m)', title='Saved future in ego frame at t0')
        axes[0, 1].set_aspect('equal', adjustable='datalim'); axes[0, 1].grid()
        axes[1, 0].plot(times, speed, label='Waypoint speed')
        axes[1, 0].axhline(row['current_speed'], color='grey', linestyle='--', label='Current speed')
        axes[1, 0].axhline(.5, color='red', linestyle=':', label='STOP threshold')
        axes[1, 0].set(xlabel='Future time (s)', ylabel='Planar speed (m/s)'); axes[1, 0].legend(); axes[1, 0].grid()
        axes[1, 1].plot(times, xyz[:, 1])
        for bound in (-2, -.5, .5, 2):
            axes[1, 1].axhline(bound, color='grey', linestyle=':', alpha=.6)
        axes[1, 1].set(xlabel='Future time (s)', ylabel='Left offset (m)', title='Canonical 0.5m nudge threshold'); axes[1, 1].grid()
        fig.suptitle(f'Case {number:02d}: {clip}\nGeometric extractor: {result["long"]} / {result["lat"]}; not human intent validation')
        fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(OUT/'extractor_plots'/name, dpi=140); plt.close(fig)
        record = dict(case=number, clip_id=clip, long=result['long'], lat=result['lat'], target_timestamp_us=row['t0_us'],
                      camera_timestamp_us=int(actual[0]), camera='camera_front_wide_120fov', figure='extractor_plots/'+name,
                      diagnostics=result['diagnostics'])
        save_json(metadata, record); records.append(record)
        print(f'Extractor plot {number}/20: {clip}', flush=True)
    save_json(OUT/'extractor_manifest.json', records)
    write_preserving_reviews(OUT/'extractor_review.csv', [{k:v for k,v in r.items() if k!='diagnostics'} | dict(human_judgment='', reviewer='', notes='') for r in records])
    contact_sheet([OUT/r['figure'] for r in records], OUT/'extractor_contact_sheet.jpg')
    raw_control = json.loads((ROOT/'output/week4/collision_investigation/raw_frame_control.json').read_text())
    raw_by_id = {r['clip_id']:r for r in raw_control['cases']}
    summaries = []
    for case in sanity['cases']:
        clip = case['clip_id']; row = rows[clip]; previous = raw_by_id[clip]
        raw_path = ROOT/f'output/week4/collision_investigation/{clip}.raw_obstacles.parquet'
        assert digest(raw_path) == previous['raw_parquet_sha256']
        shutil.copy2(raw_path, OUT/'evidence'/raw_path.name)
        raw = pd.read_parquet(raw_path)
        yaws = trajectory_headings(row['trajectory_rotation']); steps = []; worst = None
        for index, (xyz, yaw, boxes) in enumerate(zip(row['trajectory'], yaws, row['obstacle_boxes_by_time'])):
            ego = [*xyz[:2], yaw, 4.8, 2.]
            hit = np.asarray(boxes)[overlaps_many(ego, boxes)] if boxes else []
            if len(hit): steps.append(index+1)
            for box in hit:
                margin = sat_margin(ego, box)
                if worst is None or margin > worst['sat_margin_m']:
                    worst = dict(step=index+1, sat_margin_m=margin, ego_box=ego, obstacle_box=box.tolist())
        assert worst
        targets = [row['t0_us'], row['t0_us']+min(steps)*100_000, row['t0_us']+worst['step']*100_000]
        images, actual = camera_frames(avdi, clip, targets)
        fig, axes = plt.subplots(2, 3, figsize=(17, 9))
        for ax, image, timestamp, title in zip(axes[0], images, actual, ['At original t0', 'Near first overlap', 'Near maximum SAT margin']):
            ax.imshow(image); ax.axis('off'); ax.set_title(f'{title}\nCamera {int(timestamp)/1e6:.3f}s')
        ax = axes[1, 0]
        xy = np.asarray(row['trajectory']); ax.plot(xy[:, 0], xy[:, 1], color='grey', label='Saved future')
        for box, color, label in [(worst['ego_box'], 'blue', 'Ego proxy'), (worst['obstacle_box'], 'red', 'Obstacle label')]:
            x,y,yaw,length,width = box; c,s=np.cos(yaw),np.sin(yaw)
            vertices=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[length/2,width/2]
            vertices=vertices@np.array([[c,s],[-s,c]])+[x,y]
            ax.add_patch(Polygon(vertices, fill=False, color=color, label=label))
        x,y=worst['ego_box'][:2]; ax.set_xlim(x-12,x+12); ax.set_ylim(y-8,y+8)
        ax.set_aspect('equal'); ax.grid(); ax.legend(fontsize=8); ax.set(xlabel='t0 forward x (m)', ylabel='t0 left y (m)', title='Maximum projected overlap')
        tracks = []
        for track in previous['tracks']:
            subset=raw[raw.track_id.astype(str)==track['track_id']]
            for field, color in [('center_x','tab:blue'),('center_y','tab:orange')]:
                axes[1,1].plot(subset.timestamp_us/1e6, subset[field], label=f'{track["track_id"]} {field}', color=color)
            tracks.append(track)
        axes[1,1].set(xlabel='Clip time (s)', ylabel='Raw rig center (m)', title='Flagged raw tracks; no motion transform'); axes[1,1].legend(fontsize=8); axes[1,1].grid()
        axes[1,2].step(np.arange(1,65)/10, [int(i in steps) for i in range(1,65)], where='mid')
        axes[1,2].set(xlabel='Future time after t0 (s)', ylabel='Overlap flag', title='Complete-coverage clip'); axes[1,2].set_yticks([0,1]); axes[1,2].grid()
        fig.suptitle(f'{clip}\nProjected overlap {len(steps)*.1:.1f}s; max SAT margin {worst["sat_margin_m"]:.3f}m; actor identity unresolved')
        fig.tight_layout(rect=(0,0,1,.94)); name=clip+'.png'; fig.savefig(OUT/'overlaps'/name,dpi=140); plt.close(fig)
        automobile=all(t['label_classes']==['automobile'] for t in tracks)
        persistent=max(t['observations'] for t in tracks)>=10
        category=('Possible ego/self label - persistent near-rig automobile' if automobile and persistent else
                  'Possible ego/self label or transient label artifact - sparse evidence' if automobile else
                  'Other-actor heavy-truck overlap - box/reference/footprint ambiguity')
        item=dict(clip_id=clip, suggested_category=category, conclusion='UNRESOLVED; not a validated physical collision',
                  first_step=min(steps), overlap_steps=steps, overlap_duration_s=len(steps)*.1, maximum=worst,
                  camera_target_timestamps_us=targets, camera_actual_timestamps_us=actual.tolist(), tracks=tracks,
                  raw_overlap_observations=previous['raw_overlap_observations'], raw_parquet_sha256=digest(raw_path),
                  vehicle_metadata=previous['vehicle_metadata'], figure='overlaps/'+name,
                  evidence_origin='Previously retrieved raw labels, hash-verified; fresh pinned camera decode and realigned geometry')
        save_json(OUT/'overlaps'/(clip+'.json'),item); summaries.append(item)
        print(f'Overlap packet: {clip}',flush=True)
    save_json(OUT/'overlap_categories.json',summaries)
    write_csv(OUT/'overlap_categories.csv',[dict(clip_id=r['clip_id'],suggested_category=r['suggested_category'],conclusion=r['conclusion'],
              overlap_duration_s=r['overlap_duration_s'],maximum_sat_margin_m=r['maximum']['sat_margin_m'],
              track_ids=';'.join(t['track_id'] for t in r['tracks']),figure=r['figure']) for r in summaries])
    contact_sheet([OUT/r['figure'] for r in summaries],OUT/'overlap_contact_sheet.jpg',columns=2)
    save_json(OUT/'evidence/raw_frame_control.json',raw_control)
    for name in ['scripts/build_cpu_review_package.py','scripts/review_sheet.py','scripts/realign_obstacles.py','scripts/check_gt_collisions.py','eval/obstacles.py','eval/collision.py','selection/traj_intent.py']:
        destination=OUT/'source'/name; destination.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/name,destination)
    save_json(OUT/'provenance.json',dict(dataset_revision=revision,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              case_selection='Exact existing configs/week4_20_clips.txt; the prepared perturbation dev list reused for extractor diagnostics; no distinct 20-case extractor list found',
              camera_feature='camera_front_wide_120fov',camera_policy='SDK closest-before; maximum allowed timestamp difference 100ms',
              export_sha256=digest(SOURCE/'ground_truth.jsonl'),extractor_sha256=digest(ROOT/'selection/traj_intent.py'),
              gpu_used=False,independent_human_review=False,labels_or_footprints_changed=False))
    print('Rendering and evidence assembly complete',flush=True)


if __name__=='__main__':
    main()
