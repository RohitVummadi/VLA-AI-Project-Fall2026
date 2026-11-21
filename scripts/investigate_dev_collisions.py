"""Recompute dev GT collision sanity from pinned aligned export; no filtering."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = 'f8bee36423116a7cbf8f209539e2a2024b347383'

def main():
    output = ROOT / 'output/week4/collision_investigation'
    output.mkdir(parents=True, exist_ok=True)
    # Pin the exact archived implementation, whose boxes use x,y,yaw,length,width.
    source = subprocess.check_output(['git','show', SOURCE_COMMIT+':eval/collision.py'],cwd=ROOT)
    namespace = {'__name__':'archived_collision'}
    exec(compile(source, 'archived_collision.py', 'exec'), namespace)
    (output/'archived_collision.py').write_bytes(source)
    overlap = namespace['overlaps_many']
    dev = {r['clip_id']:r for r in csv.DictReader((ROOT/'configs/splits/dev.csv').open())}
    revision = (ROOT/'configs/dataset_revision.txt').read_text().strip()
    gt_path = ROOT/'data/week4/dev_gt.jsonl'
    coverage = {}; records = []; cases = []; seen = set()
    from eval.student_b_collision import overlaps as local_overlap
    for line in gt_path.open():
        row = json.loads(line); clip = row['clip_id']
        assert clip in dev and clip not in seen
        seen.add(clip)
        assert row['dataset_revision']==revision and row['frame']=='ego_at_t0'
        assert row['time_step_s']==.1 and row['t0_us']==int(dev[clip]['t0_us'])
        status = row['obstacle_status']; coverage[status]=coverage.get(status,0)+1
        if status != 'complete':
            records.append(dict(clip_id=clip,status=status,collision='',overlap_steps='',max_sat_margin_m=''))
            continue
        assert row['obstacle_frame']=='ego_at_t0'
        assert row['obstacle_covered_waypoints']==64
        assert row['obstacle_timestamps_us']==[row['t0_us']+100000*i for i in range(1,65)]
        rotations=np.asarray(row['trajectory_rotation']); yaw=namespace['trajectory_headings'](rotations)
        xy=np.asarray(row['trajectory'])[:,:2]; boxes=row['obstacle_boxes_by_time']
        assert len(boxes)==64 and all(b is not None for b in boxes)
        hit_steps=[]; worst=None
        for step,(point,heading,obstacles) in enumerate(zip(xy,yaw,boxes)):
            if not obstacles: continue
            obstacles=np.asarray(obstacles,float); ego=np.array([*point,heading,4.8,2.])
            hits=overlap(ego,obstacles)
            # Verify the independent local rectangle implementation agrees on every flagged box.
            for box in obstacles[hits]:
                assert local_overlap(ego[[0,1,3,4,2]],box[[0,1,3,4,2]])
                axes=np.array([[np.cos(heading),np.sin(heading)],[-np.sin(heading),np.cos(heading)],
                               [np.cos(box[2]),np.sin(box[2])],[-np.sin(box[2]),np.cos(box[2])]])
                def radii(b):
                    basis=np.array([[np.cos(b[2]),np.sin(b[2])],[-np.sin(b[2]),np.cos(b[2])]])
                    return np.abs(axes@basis.T)@(b[3:]/2)
                margin=float(np.min(radii(ego)+radii(box)-np.abs(axes@(box[:2]-ego[:2]))))
                if worst is None or margin>worst['maximum_sat_margin_m']:
                    c,s=np.cos(heading),np.sin(heading)
                    relative=(box[:2]-point)@np.array([[c,-s],[s,c]])
                    worst=dict(clip_id=clip,maximum_step=step+1,maximum_sat_margin_m=margin,
                               ego_box=ego.tolist(),obstacle_box=box.tolist(),
                               obstacle_center_relative_to_ego_xy_m=relative.tolist())
            if hits.any(): hit_steps.append(step+1)
        records.append(dict(clip_id=clip,status='complete',collision=bool(hit_steps),overlap_steps=len(hit_steps),
                            max_sat_margin_m=worst['maximum_sat_margin_m'] if worst else 0))
        if not hit_steps: continue
        worst.update(first_step=hit_steps[0],overlap_steps=len(hit_steps),
                     overlap_duration_s=len(hit_steps)/10,overlap_times_s=[s/10 for s in hit_steps])
        cases.append(worst)
        step=worst['maximum_step']-1
        fig,ax=plt.subplots(figsize=(7,6)); ax.plot(xy[:,0],xy[:,1],label='Logged GT future')
        from eval.student_b_collision import rectangle
        for box,color in [(worst['ego_box'],'blue')]+[(b,'orange') for b in boxes[step]]:
            corners=rectangle(np.array(box)[[0,1,3,4,2]]); closed=np.vstack((corners,corners[0]))
            ax.plot(closed[:,0],closed[:,1],color=color,alpha=.8)
        center=xy[step];ax.set_xlim(center[0]-12,center[0]+12);ax.set_ylim(center[1]-12,center[1]+12)
        ax.set_aspect('equal');ax.set(xlabel='t0-frame x (m)',ylabel='t0-frame y (m)',
            title=clip+'\nGT overlap at '+str((step+1)/10)+'s; rig-centered footprint')
        ax.legend();fig.tight_layout();fig.savefig(output/(clip+'.png'),dpi=160);plt.close(fig)
    assert seen==set(dev)
    n=coverage.get('complete',0)
    summary=dict(status='INVESTIGATED_NOT_VALIDATED',dev_clips=len(dev),coverage=coverage,
        scored_dev_clips=n,gt_collision_clips=len(cases),gt_collision_rate=len(cases)/n,
        dataset_revision=revision,ground_truth_sha256=hashlib.sha256(gt_path.read_bytes()).hexdigest(),
        collision_source_commit=SOURCE_COMMIT,collision_source_sha256=hashlib.sha256(source).hexdigest(),
        box_layout='x,y,yaw_radians,length,width',ego_footprint='4.8m by 2.0m centered at rig origin',
        cases=cases,limitations='No self-label filtering or footprint correction. Planar waypoint overlap with autogenerated non-reactive futures. Partial/unavailable clips excluded.')
    (output/'dev_collision_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (output/'dev_collision_cases.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    text=f"""# Dev-only collision investigation

Status: investigated, not validated.

Scored {n} of {len(dev)} dev clips with complete obstacle coverage. Flagged {len(cases)} clips ({100*len(cases)/n:.2f}%). Coverage: {coverage}.

Recomputed using the pinned archived rectangle implementation. Every flagged box also overlaps under the independently implemented local rectangle test. Metadata and all 64 target timestamps were checked. Boxes in this archive use [x,y,yaw,length,width], unlike the local geometry function; explicit reordering avoids mixing layouts. No thresholds, filters, dimensions or offsets were changed.

Each flagged dev clip has a figure showing its largest overlap, a JSON case with first overlap, duration, maximum separating-axis margin and ego-relative obstacle center, and a row in the CSV. These inspect projected geometry; they do not establish physical collision or object identity.

Prior raw-data diagnostics on three selected clips found near-rig automobile tracks with centers about 0.9-1.0m forward and near the rig centerline; two persisted for several seconds. This supports a self-label or reference-convention hypothesis, but does not prove identity. Those selected diagnostics do not establish the cause for all dev cases. Vehicle rear-axle-to-body-center metadata alone does not establish the trajectory reference point.

Remaining validation: identify the overlapping actors using camera/track evidence and source-label definitions; verify rig/trajectory/body-center calibration and quaternion frame semantics. Only an evidence-supported correction should be versioned and followed by another GT check. Until then, do not present predicted overlap rates as validated collision accuracy. Do not remove nearby boxes or shift the footprint just to reduce this rate.

No additional GPU work or test trajectory evaluation was performed in this recomputation.
"""
    (output/'FINDINGS.md').write_text(text,encoding='utf-8')
    print(text)

if __name__=='__main__':
    main()
