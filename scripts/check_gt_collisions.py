"""Inspect ground-truth footprint overlaps before trusting collision rates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from eval.collision import collision_flag, ego_box, trajectory_headings, overlaps_many


def inspect(rows):
    counts=Counter();hits=[];covered=0
    for row in rows:
        counts[row.get('obstacle_status','unavailable')]+=1
        if row.get('obstacle_status')!='complete':continue
        expected=row['t0_us']+np.arange(1,65)*100_000
        if row.get('obstacle_frame')!='ego_at_t0' or not np.array_equal(row['obstacle_timestamps_us'],expected):
            raise ValueError('Ground-truth obstacle frame/time mismatch')
        covered+=1;headings=trajectory_headings(row['trajectory_rotation'])
        footprint = row.get('obstacle_ego_footprint', (0.0, 4.8, 2.0))
        if not collision_flag(row['trajectory'],headings,row['obstacle_boxes_by_time'],footprint=footprint):continue
        for index,(xyz,yaw,boxes) in enumerate(zip(row['trajectory'],headings,row['obstacle_boxes_by_time'])):
            ego=ego_box(xyz[:2],yaw,footprint)
            overlap=overlaps_many(ego,boxes) if boxes else np.array([],dtype=bool)
            if overlap.any():
                hits.append(dict(clip_id=row['clip_id'],timestamp_us=int(expected[index]),
                    future_step=index+1,ego_box=ego,
                    overlapping_boxes=np.asarray(boxes)[overlap].tolist(),
                    obstacle_sources=row.get('obstacle_sources',[])))
                break
    return dict(clips=sum(counts.values()),coverage=dict(counts),covered_clips=covered,
                gt_collision_clips=len(hits),gt_collision_rate=len(hits)/covered if covered else None,
                cases=hits,status='REQUIRES_CASE_REVIEW',
                assumptions='Uses recorded ego dimensions if present or the legacy centered 4.8m x 2.0m footprint. Touching counts. Missing boxes are excluded.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ground-truth',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with args.ground_truth.open() as stream:result=inspect(map(json.loads,stream))
    result['ground_truth_sha256']=hashlib.sha256(args.ground_truth.read_bytes()).hexdigest()
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
