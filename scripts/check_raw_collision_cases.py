"""Raw-frame overlap control; no t0 transform or interpolation."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from eval.student_b_collision import overlaps

ROOT=Path(__file__).resolve().parents[1]
def main():
 p=ROOT/'output/week4/collision_investigation'
 summary=json.loads((p/'dev_collision_summary.json').read_text()); cases=[]
 for case in summary['cases']:
  path=p/(case['clip_id']+'.raw_obstacles.parquet');raw=pd.read_parquet(path)
  df=raw[(raw.timestamp_us>=5200000)&(raw.timestamp_us<=11500000)].copy()
  assert df.reference_frame.eq('rig').all()
  assert df.timestamp_us.eq(df.reference_frame_timestamp_us).all()
  rot=Rotation.from_quat(df[['orientation_x','orientation_y','orientation_z','orientation_w']].to_numpy())
  forward=rot.apply(np.tile([1.,0.,0.],(len(df),1)))
  yaw=np.arctan2(forward[:,1],forward[:,0])
  boxes=np.column_stack((df[['center_x','center_y','size_x','size_y']].to_numpy(),yaw))
  hit=np.array([overlaps([0,0,4.8,2,0],b) for b in boxes])
  tracks=[]
  for identity in df.loc[hit,'track_id'].unique():
   track=df[df.track_id==identity]; xyz=track[['center_x','center_y','center_z']].to_numpy(); med=np.median(xyz,axis=0)
   tracks.append(dict(track_id=str(identity),label_classes=track.label_class.unique().tolist(),observations=len(track),
     raw_overlap_observations=int((df.loc[hit,'track_id']==identity).sum()),
     median_rig_center_xyz_m=med.tolist(),max_xy_displacement_from_median_m=float(np.linalg.norm(xyz[:,:2]-med[:2],axis=1).max())))
  cases.append(dict(clip_id=case['clip_id'],raw_overlap_observations=int(hit.sum()),tracks=tracks,
   raw_parquet_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),vehicle_metadata=(p/(case['clip_id']+'.vehicle_dimensions.txt')).read_text()))
 report=dict(status='RAW_LABEL_OVERLAPS_CONFIRMED_NOT_VALIDATED_COLLISIONS',
  method='Raw timestamp-local rig boxes vs centered 4.8x2m ego footprint. No motion transform or interpolation.',
  dataset_revision=summary['dataset_revision'],cases=cases,
  conclusion='All five dev cases overlap directly in raw coordinates. T0 alignment/interpolation cannot be the sole cause. Identity and reference convention unresolved.')
 (p/'raw_frame_control.json').write_text(json.dumps(report,indent=2)+'\n')
 text='''# Collision validation decision

Validation is not passed. The five flagged cases are reproducible in raw labels.

The 300-dev check scores 242 completely covered clips, with five overlaps (2.07%). The 33 partial and 25 unavailable clips are excluded. All five flagged clips also contain overlaps when raw boxes are compared directly with a 4.8m x 2.0m rig-centered ego rectangle at their own timestamps. This control performs no ego-motion transform or interpolation, so these operations cannot be the sole cause.

| Clip prefix | Raw overlapping observations | Label / track |
|---|---:|---|
'''
 for c in cases:
  text+='| '+c['clip_id'][:8]+' | '+str(c['raw_overlap_observations'])+' | '+', '.join('/'.join(t['label_classes'])+' / '+t['track_id'] for t in c['tracks'])+' |\n'
 text+='''
Three labels are near-centerline automobiles, consistent with possible ego self-labeling or reference/label errors. Two cases involve heavy trucks; a blanket nearby-automobile filter would not resolve all cases. Proximity, dimensions and persistence do not prove actor identity.

Vehicle metadata includes rear_axle_to_bbox_center, but it alone does not establish the rig/model reference point or justify a footprint shift. Official coordinate documentation defines anchor and rig frames but supplies no universal self-track exclusion rule.

No boxes were filtered, footprints shifted, or dimensions/thresholds changed. Preserve 5/242 as an unvalidated overlap diagnostic and withhold validated model collision comparisons. The available evidence does not support a universal correction.

To pass validation, identify the actors in synchronized camera/track views or obtain provider definitions for ego/self labeling and rig/body reference. Apply a confirmed correction consistently, add a regression test, and rerun the full-dev check. Raw labels alone cannot determine that correction.

Sources: https://github.com/NVlabs/physical_ai_av/wiki/2.--Coordinate-Systems and https://github.com/NVlabs/physical_ai_av/blob/main/src/physical_ai_av/calibration.py . Raw-input hashes and per-track diagnostics are in raw_frame_control.json. Reproduce with python scripts/check_raw_collision_cases.py after retrieving the five raw parquet inputs.
'''
 (p/'VALIDATION_DECISION.md').write_text(text,encoding='utf-8');print(text)
if __name__=='__main__': main()
