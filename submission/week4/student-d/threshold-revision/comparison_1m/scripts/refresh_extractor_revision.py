"""Regenerate user-approved extractor labels from preserved futures, CPU only."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from selection.traj_intent import extract_traj_intent
from scripts.calibrate_extractor import split_flags


def refresh():
    root=Path('submission/week4');revision=root/'student-d/threshold-revision'
    before=revision/'before'
    with Path('configs/extractor_threshold_decisions.csv').open(newline='') as stream:
        decisions=list(csv.DictReader(stream))
    changes={r['parameter']:(float(r['starting_value']),float(r['final_value'])) for r in decisions if float(r['starting_value'])!=float(r['final_value'])}
    if len(decisions)!=14 or changes!={'nudge_peak_min_m':(.5,1.)}:
        raise ValueError('Expected only the user-approved nudge minimum change')
    with (before/'configs/gt_intents.csv').open() as stream:
        old={r['clip_id']:r for r in csv.DictReader(stream)}
    manifests={}
    for split in ['dev','test']:
        with Path(f'configs/splits/{split}.csv').open() as stream:
            for row in csv.DictReader(stream):manifests[row['clip_id']]={**row,'split':split}
    arrays=np.load(root/'student-d/gt_trajectories.npz',allow_pickle=False)
    ids=arrays['clip_ids'].tolist()
    if len(ids)!=1300 or len(set(ids))!=1300 or set(ids)!=set(old) or set(ids)!=set(manifests):
        raise ValueError('Saved futures must match all1300 published split clips')
    labels=[];diff=[];review_changes=[];mismatches=[];turn_mismatches=[]
    with (root/'report-inputs/calibration/reviewer1.csv').open() as stream:
        reviewed={r['clip_id'] for r in csv.DictReader(stream)}
    for clip,path,speed in zip(ids,arrays['trajectories'],arrays['speeds']):
        intent=extract_traj_intent(path,float(speed));row=dict(clip_id=clip,long=intent['long'],lat=intent['lat']);labels.append(row)
        original=old[clip]
        if (row['long'],row['lat'])!=(original['long'],original['lat']):
            if row['long']!=original['long'] or not original['lat'].startswith('NUDGE_') or row['lat']!='UNKNOWN':
                raise ValueError('Unexpected label change outside approved nudge scope')
            item=dict(clip_id=clip,split=manifests[clip]['split'],previous_long=original['long'],previous_lat=original['lat'],long=row['long'],lat=row['lat'],peak_offset_m=abs(intent['diagnostics']['peak_signed_lateral_offset_m']))
            diff.append(item)
            if clip in reviewed:review_changes.append(item)
        stop,turn=split_flags(row)
        manifest=manifests[clip]
        # Match the original calibrator's split-flag definitions.
        expected=(manifest['is_stop_or_deceleration'].lower()=='true',manifest['is_turn_or_lane_change'].lower()=='true')
        if (stop,turn)!=expected:mismatches.append(dict(**row,split_stop=expected[0],split_turn=expected[1]))
        turn_only=row['lat'].startswith('TURN_')
        if (stop,turn_only)!=expected:turn_mismatches.append(dict(**row,split_stop=expected[0],split_turn=expected[1]))
    labels.sort(key=lambda r:r['clip_id'])
    def write(path,rows,fields):
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    write(Path('configs/gt_intents.csv'),labels,['clip_id','long','lat'])
    fields=['clip_id','split','previous_long','previous_lat','long','lat','peak_offset_m']
    write(revision/'label_changes.csv',diff,fields);write(revision/'reviewed_label_changes.csv',review_changes,fields)
    approval=dict(status='APPLIED_ON_USER_INSTRUCTION',applied_date='2026-11-11',instruction='apply and it change the report accordingly based on the csv from student d',source_csv_sha256=hashlib.sha256(Path('configs/extractor_threshold_decisions.csv').read_bytes()).hexdigest(),reviewer_signoff='Both reviewer names and decision date remain blank in the supplied CSV',instructor_confirmation='not_recorded',changed_parameters={'nudge_peak_min_m':dict(before=.5,after=1.)},unchanged_parameters=13,keep_rule='peak absolute offset below0.5m; sub1m former nudges become UNKNOWN, not KEEP')
    Path('configs/extractor_threshold_approval.json').write_text(json.dumps(approval,indent=2)+'\n')
    summary=dict(**approval,clips=1300,changed_labels=len(diff),changed_dev_labels=sum(r['split']=='dev' for r in diff),changed_test_labels=sum(r['split']=='test' for r in diff),changed_review_examples=len(review_changes),long_histogram=dict(Counter(r['long'] for r in labels)),lat_histogram=dict(Counter(r['lat'] for r in labels)),split_joint_agreement=1-len(mismatches)/1300,disagreements=len(mismatches),turn_only_joint_agreement=1-len(turn_mismatches)/1300,turn_only_disagreements=len(turn_mismatches),extractor_sha256=hashlib.sha256(Path('selection/traj_intent.py').read_bytes()).hexdigest(),labels_sha256=hashlib.sha256(Path('configs/gt_intents.csv').read_bytes()).hexdigest(),source_npz_sha256=hashlib.sha256((root/'student-d/gt_trajectories.npz').read_bytes()).hexdigest(),scope='All1300 existing futures for assigned extractor validation only; no model test performance or test tuning')
    for path in [revision/'summary.json',root/'report-inputs/extractor_threshold_revision.json']:path.write_text(json.dumps(summary,indent=2)+'\n')
    provenance=json.loads((before/'configs/gt_intents.provenance.json').read_text())
    provenance.update(status='user_approved_threshold_revision_pending_joint_human_validation',previous_labels_sha256=provenance['labels_sha256'],labels_sha256=summary['labels_sha256'],extractor_sha256=summary['extractor_sha256'],revision_record='submission/week4/student-d/threshold-revision/summary.json',execution='Offline rerun from saved NPZ; original source_job/source_status are historical export provenance, not the current extractor run',approval=approval)
    Path('configs/gt_intents.provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    cal=root/'report-inputs/calibration';status=json.loads((cal/'summary.json').read_text());status.update({k:summary[k] for k in ['long_histogram','lat_histogram','split_joint_agreement','disagreements','turn_only_joint_agreement','turn_only_disagreements']});status.update(threshold_decisions='Applied on user instruction; reviewer sign-off and reconciliation pending',current_extractor_sha256=summary['extractor_sha256'],review_figures_revision='Historical0.5m nudge minimum; original judgments preserved')
    (cal/'summary.json').write_text(json.dumps(status,indent=2)+'\n')
    for name,rows in [('split_disagreements.csv',mismatches),('turn_only_disagreements.csv',turn_mismatches)]:write(cal/name,rows,['clip_id','long','lat','split_stop','split_turn'])
    (cal/'threshold_decisions.csv').write_bytes(Path('configs/extractor_threshold_decisions.csv').read_bytes())
    return summary


if __name__=='__main__':
    print(json.dumps(refresh(),indent=2))
