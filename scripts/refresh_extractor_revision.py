"""Reproduce the co-owners' finalized0.5m extractor labels from saved futures."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from selection.traj_intent import extract_traj_intent


def refresh():
    root=Path('submission/week4');out=root/'student-d/coowner_finalization';out.mkdir(exist_ok=True)
    with Path('configs/extractor_threshold_decisions.csv').open() as stream:
        decisions=list(csv.DictReader(stream))
    digest=hashlib.sha256(Path('selection/traj_intent.py').read_bytes()).hexdigest()
    if (len(decisions)!=14 or len({r['parameter'] for r in decisions})!=14
            or any(float(r['final_value'])!=float(r['starting_value']) for r in decisions)
            or any(r['reviewer1_name']!='Owen' or r['reviewer2_name']!='Adeniyi Onaolapo'
                   or r['decision_date']!='2026-11-11' or r['affected_source_revision']!='sha256:'+digest for r in decisions)
            or next(float(r['final_value']) for r in decisions if r['parameter']=='nudge_peak_min_m')!=.5):
        raise ValueError('Final CSV must retain all14 source values and match the reviewed extractor')
    baseline=root/'student-d/threshold-revision/before/configs/gt_intents.csv'
    with baseline.open() as stream:original={r['clip_id']:(r['long'],r['lat']) for r in csv.DictReader(stream)}
    saved=np.load(root/'student-d/gt_trajectories.npz',allow_pickle=False)
    if len(saved['clip_ids'])!=1300 or len(set(saved['clip_ids']))!=1300 or set(saved['clip_ids'])!=set(original):
        raise ValueError('Require exactly the1300 verified source clips')
    rows=[]
    for clip,path,speed in zip(saved['clip_ids'],saved['trajectories'],saved['speeds']):
        label=extract_traj_intent(path,float(speed))
        if (label['long'],label['lat'])!=original[str(clip)]:raise ValueError('Restored labels differ from reviewed source')
        rows.append(dict(clip_id=str(clip),long=label['long'],lat=label['lat']))
    rows.sort(key=lambda row:row['clip_id'])
    with Path('configs/gt_intents.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['clip_id','long','lat'],lineterminator='\n');writer.writeheader();writer.writerows(rows)
    with (root/'student-d/threshold-revision/comparison_1m/configs/gt_intents.csv').open() as stream:
        compared={r['clip_id']:(r['long'],r['lat']) for r in csv.DictReader(stream)}
    restored=sum((r['long'],r['lat'])!=compared[r['clip_id']] for r in rows)
    approval=dict(status='COOWNER_FINAL_RETAINED_VALUES_RESTORED',decision_date='2026-11-11',nudge_peak_min_m=.5,reviewer1='Owen',reviewer2='Adeniyi Onaolapo',confirmation_source='Owen reports Adeniyi agreement; finalized CSV and reconciliation published on B-Week-4',source_commit='9ae6d8bc8528f5873988249f2f0575b30881a5a7',source_csv_sha256=hashlib.sha256(Path('configs/extractor_threshold_decisions.csv').read_bytes()).hexdigest(),extractor_sha256=digest,earlier_user_directed_1m_revision='Preserved as comparison, superseded by this user-authorized co-owner finalization',independent_human_provenance='Not established by the reported reconciliation')
    Path('configs/extractor_threshold_approval.json').write_text(json.dumps(approval,indent=2)+'\n')
    summary=dict(**approval,clips=1300,restored_labels_from_1m=restored,changed_labels_from_original=0,long_histogram=dict(Counter(r['long'] for r in rows)),lat_histogram=dict(Counter(r['lat'] for r in rows)),labels_sha256=hashlib.sha256(Path('configs/gt_intents.csv').read_bytes()).hexdigest(),comparison_scope='1.0m archived comparison;0.5m canonical',comparison_1m_nudge_left=67,comparison_1m_nudge_right=77,comparison_1m_unknown=429)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'report-inputs/extractor_threshold_revision.json').write_text(json.dumps(summary,indent=2)+'\n')
    provenance=json.loads((root/'student-d/threshold-revision/before/configs/gt_intents.provenance.json').read_text())
    provenance.update(status='coowner_finalized_geometric_labels_reconciliation_reported_complete',labels_sha256=summary['labels_sha256'],extractor_sha256=digest,approval=approval,validation='All1300 saved futures reproduce original labels; reconciliation is not population accuracy or proof of independent human review')
    Path('configs/gt_intents.provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    cal=root/'report-inputs/calibration/summary.json';d=json.loads(cal.read_text());d.update(status='JOINT_RECONCILIATION_REPORTED_COMPLETE',long_histogram=summary['long_histogram'],lat_histogram=summary['lat_histogram'],reconciliation='Reported complete for original0.5m extractor:9 no and16 uncertain fields resolved',threshold_decisions='Co-owners retain all14 original values; names/date recorded in source CSV',current_extractor_sha256=digest,review_figures_revision='Original0.5m labels match restored active revision');cal.write_text(json.dumps(d,indent=2)+'\n')
    return summary


if __name__=='__main__':print(json.dumps(refresh(),indent=2))
