"""Create real-future diagnostics and independent human calibration sheets."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from eval.headroom import flag, read_jsonl


GROUPS=('STOP','DECELERATE','MAINTAIN_ACCELERATE','NUDGE_LANE_CHANGE','TURN_LEFT','TURN_RIGHT')


def belongs(row, group):
    if group=='MAINTAIN_ACCELERATE':return row['long'] in ('MAINTAIN','ACCELERATE')
    if group=='NUDGE_LANE_CHANGE':return row['lat'].startswith(('NUDGE_','LANE_CHANGE_'))
    return row['lat']==group if group.startswith('TURN_') else row['long']==group


def split_flags(row):
    return (row['long'] in ('STOP','DECELERATE'),
            row['lat'].startswith(('TURN_','LANE_CHANGE_')))


def select_examples(rows):
    pool=sorted(rows,key=lambda r:r['clip_id']);random.Random(42).shuffle(pool)
    used=set();chosen=[];missing={}
    # Reserve rare classes first; do not duplicate a clip in different groups.
    for group in sorted(GROUPS,key=lambda g:sum(belongs(r,g) for r in pool)):
        candidates=[r for r in pool if r['clip_id'] not in used and belongs(r,group)][:5]
        chosen.extend((group,r) for r in candidates)
        used.update(r['clip_id'] for r in candidates)
        if len(candidates)<5:missing[group]=5-len(candidates)
    chosen.sort(key=lambda item:(GROUPS.index(item[0]),item[1]['clip_id']))
    return chosen,missing


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ground-truth',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    from scripts.audit_splits import audit
    audit()
    manifest=[]
    for name in ('dev','test'):
        with Path(f'configs/splits/{name}.csv').open(newline='') as f:manifest.extend(csv.DictReader(f))
    rows=read_jsonl(a.ground_truth);by_id={r['clip_id']:r for r in rows}
    if len(rows)!=1300 or len(by_id)!=1300 or set(by_id)!={r['clip_id'] for r in manifest}:
        raise ValueError('Require exactly the 1,300 fixed ground-truth clips')
    revision=Path('configs/dataset_revision.txt').read_text().strip()
    if any(r.get('dataset_revision')!=revision for r in rows):raise ValueError('Wrong dataset pin')
    mismatches=[];turn_only_mismatches=[]
    for entry in manifest:
        row=by_id[entry['clip_id']]
        if row['t0_us']!=int(entry['t0_us']):raise ValueError('Split timestamp mismatch')
        stop,turn=split_flags(row)
        if stop!=flag(entry['is_stop_or_deceleration']) or row['lat'].startswith('TURN_')!=flag(entry['is_turn_or_lane_change']):
            turn_only_mismatches.append(dict(clip_id=row['clip_id'],long=row['long'],lat=row['lat'],
                split_stop=entry['is_stop_or_deceleration'],split_turn=entry['is_turn_or_lane_change']))
        if stop!=flag(entry['is_stop_or_deceleration']) or turn!=flag(entry['is_turn_or_lane_change']):
            mismatches.append(dict(clip_id=row['clip_id'],long=row['long'],lat=row['lat'],
                split_stop=entry['is_stop_or_deceleration'],split_turn=entry['is_turn_or_lane_change']))
    chosen,missing=select_examples(rows)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    with (a.output_dir/'split_disagreements.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['clip_id','long','lat','split_stop','split_turn']);writer.writeheader();writer.writerows(mismatches)
    with (a.output_dir/'turn_only_disagreements.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['clip_id','long','lat','split_stop','split_turn']);writer.writeheader();writer.writerows(turn_only_mismatches)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import physical_ai_av
    from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
    avdi=physical_ai_av.PhysicalAIAVDatasetInterface(revision=revision)
    review=[]
    for group,row in chosen:
        data=load_physical_aiavdataset(row['clip_id'],t0_us=row['t0_us'],avdi=avdi)
        if not np.allclose(data['ego_future_xyz'].cpu().numpy()[0,0],row['trajectory'],atol=1e-5):
            raise ValueError('Official loader future differs from exported ground truth')
        camera=data['camera_indices'].tolist().index(1)
        image=data['image_frames'][camera,-1].permute(1,2,0).cpu().numpy()
        xyz=np.asarray(row['trajectory'])
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        axes[0,0].imshow(image);axes[0,0].axis('off');axes[0,0].set_title('Front wide camera near t0')
        axes[0,1].plot(xyz[:,0],xyz[:,1]);axes[0,1].plot(0,0,'ko');axes[0,1].axis('equal');axes[0,1].grid()
        axes[0,1].set(xlabel='Forward x (m)',ylabel='Left y (m)',title='Future trajectory, ego at t0')
        times=np.arange(1,65)/10
        speed=np.linalg.norm(np.diff(np.vstack((np.zeros((1,3)),xyz)),axis=0)[:,:2],axis=1)*10
        axes[1,0].plot(times,speed);axes[1,0].axhline(row['current_speed'],color='grey',linestyle='--',label='Current speed')
        axes[1,0].set(xlabel='Future time (s)',ylabel='Planar speed (m/s)');axes[1,0].legend();axes[1,0].grid()
        axes[1,1].plot(times,xyz[:,1]);axes[1,1].set(xlabel='Future time (s)',ylabel='Left offset (m)');axes[1,1].grid()
        for bound in (-2,-1,-.5,.5,1,2):axes[1,1].axhline(bound,color='grey',linestyle=':',alpha=.5)
        fig.suptitle(f"{row['clip_id']}\nProvisional {row['long']} / {row['lat']}; heading change {row['diagnostics']['heading_change_deg']:.2f} deg")
        fig.tight_layout()
        name=f"{row['clip_id']}.png";fig.savefig(a.output_dir/name,dpi=150);plt.close(fig)
        review.append(dict(clip_id=row['clip_id'],group=group,provisional_long=row['long'],provisional_lat=row['lat'],
            figure=name,camera_index=1,frame_timestamp_us=int(data['absolute_timestamps'][camera,-1])))
    for name in ('reviewer1.csv','reviewer2.csv'):
        with (a.output_dir/name).open('x',newline='') as f:
            fields=['clip_id','group','provisional_long','provisional_lat','figure','camera_index','frame_timestamp_us',
                    'long_correct','lat_correct','reviewer_name','review_date','notes']
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(review)
    summary=dict(clips=1300,long_histogram=dict(Counter(r['long'] for r in rows)),
        lat_histogram=dict(Counter(r['lat'] for r in rows)),split_joint_agreement=1-len(mismatches)/1300,
        disagreements=len(mismatches),review_examples=len(review),missing_review_examples=missing,
        split_flag_mapping=dict(stop='STOP or DECELERATE',turn='TURN or LANE_CHANGE; NUDGE excluded'),
        turn_only_joint_agreement=1-len(turn_only_mismatches)/1300,turn_only_disagreements=len(turn_only_mismatches),
        dataset_revision=revision,source_sha256=hashlib.sha256(a.ground_truth.read_bytes()).hexdigest(),
        status='AWAITING_TWO_HUMAN_REVIEWS' if not missing else 'INSUFFICIENT_CLASS_EXAMPLES')
    (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
