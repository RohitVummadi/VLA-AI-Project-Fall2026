"""Describe reviewer concerns using saved futures, without changing labels or rules."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import importlib.util

# Historical review diagnostics must keep the extractor that produced their labels.
EXTRACTOR=Path("submission/week4/student-d/threshold-revision/before/selection/traj_intent.py")
spec=importlib.util.spec_from_file_location("reviewed_extractor",EXTRACTOR)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
extract_traj_intent=module.extract_traj_intent


def build():
    root=Path('submission/week4')
    output=root/'student-d/adeniyi-review'
    source=root/'student-d/gt_trajectories.npz'
    saved=np.load(source,allow_pickle=False)
    with Path('submission/week4/student-d/threshold-revision/before/configs/gt_intents.csv').open() as stream:
        labels={r['clip_id']:r for r in csv.DictReader(stream)}
    with Path('configs/splits/dev.csv').open() as stream:
        dev={r['clip_id'] for r in csv.DictReader(stream)}
    with (output/'reviewer2_repaired.csv').open() as stream:
        review={r['clip_id']:r for r in csv.DictReader(stream)}
    ids=saved['clip_ids'].tolist()
    if len(ids)!=1300 or len(set(ids))!=1300 or set(ids)!=set(labels):
        raise ValueError('Expected exactly the 1300 published clip IDs')
    rows=[]
    for clip,trajectory,speed in zip(ids,saved['trajectories'],saved['speeds']):
        intent=extract_traj_intent(trajectory,float(speed))
        if (intent['long'],intent['lat'])!=(labels[clip]['long'],labels[clip]['lat']):
            raise ValueError('Current extractor no longer reproduces saved labels')
        d=intent['diagnostics'];long,lat=intent['long'],intent['lat']
        row=dict(clip_id=clip,split='dev' if clip in dev else 'test',reviewed=clip in review,
                 long=long,lat=lat,current_speed_mps=float(speed),**d)
        row.update(nudge_peak_below_1m=lat.startswith('NUDGE') and abs(d['peak_signed_lateral_offset_m'])<1,
            maintain_with_net_speed_drop_at_least_2mps=long=='MAINTAIN' and speed-d['final_speed_mps']>=2,
            accelerate_below_proposed_relative_cutoff=long=='ACCELERATE' and d['speed_change_mps']<=max(1,.1*speed),
            turn_with_initial_speed_above_12mps=lat.startswith('TURN') and speed>12,
            stop_with_final_speed_at_least_half_mps=long=='STOP' and d['final_speed_mps']>=.5)
        rows.append(row)
    for name,subset in [('all_clip_diagnostics.csv',rows),('reviewed_clip_diagnostics.csv',[r for r in rows if r['reviewed']])]:
        with (output/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(subset)
    flags=list(rows[0])[-5:]
    groups={name:[r for r in rows if name=='all_exported' or (r['reviewed'] if name=='reviewed_30' else r['split']==name)] for name in ['all_exported','dev','test','reviewed_30']}
    summary=dict(status='DESCRIPTIVE_DIAGNOSTICS_NO_RULE_CHANGE',scope='Existing 1300-clip extractor validation export; dev/test counts separated. No test performance, threshold selection or calibration.',
        cohorts={name:dict(clips=len(group),**{flag:sum(bool(r[flag]) for r in group) for flag in flags}) for name,group in groups.items()},
        limitations=['Geometric flags do not decide whether a maneuver is intentional or a road curve.',
                    'Raising only the nudge minimum to1m makes sub1m nudges UNKNOWN under the current KEEP rule (<0.5m); it does not automatically make them KEEP.',
                    'Relative acceleration and turn-speed cutoffs are diagnostic proposals, not adopted labels.',
                    'STOP means at least ten consecutive0.1s intervals below0.5m/s anywhere in the future, even when the vehicle later moves.'],
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,EXTRACTOR,Path(__file__)]})
    (output/'diagnostics_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'report-inputs/extractor_review_diagnostics.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


if __name__=='__main__':
    print(json.dumps(build()['cohorts'],indent=2))
