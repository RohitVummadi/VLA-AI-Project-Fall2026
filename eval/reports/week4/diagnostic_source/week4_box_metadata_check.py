"""Inspect raw metadata for the three largest GT overlaps; do not change scoring."""
from pathlib import Path
import hashlib,json
import numpy as np
import physical_ai_av
from eval.obstacles import quaternion_matrices
pin=Path('configs/dataset_revision.txt').read_text().strip()
avdi=physical_ai_av.PhysicalAIAVDatasetInterface(revision=pin)
source=Path('/scratch/rvummad/week4-gt-case-review/summary.json')
cases=json.loads(source.read_text())['cases'][:3]
results=[]
for case in cases:
 clip=case['clip_id'];t0=5100000;target=t0+case['maximum_step']*100000
 table=avdi.get_clip_feature(clip,'obstacle.offline',maybe_stream=True)
 if isinstance(table,dict):table=table['obstacle.offline']
 raw=table.loc[(table['timestamp_us']-target).abs()<=100000].copy()
 assert len(raw)>0
 motion=avdi.get_clip_feature(clip,avdi.features.LABELS.EGOMOTION,maybe_stream=True)
 refs=raw['reference_frame_timestamp_us'].to_numpy(dtype=np.int64)
 poses=motion(refs).pose
 origin=motion(np.array([t0],dtype=np.int64)).pose
 r0=origin.rotation.as_matrix()[0]
 centers=raw[['center_x','center_y','center_z']].to_numpy()
 world=np.einsum('nij,nj->ni',poses.rotation.as_matrix(),centers)+poses.translation
 local=(world-origin.translation[0])@r0
 scores=np.linalg.norm(local[:,:2]-np.array(case['obstacle_box'][:2]),axis=1)
 nearest=np.argsort(scores)[:3]
 candidates=[]
 for i in nearest:
  row=raw.iloc[int(i)].to_dict()
  candidates.append(dict(raw_row=row,center_ego_t0=local[i].tolist(),xy_distance_to_saved_overlap_m=float(scores[i]),time_delta_us=int(row['timestamp_us'])-target))
 results.append(dict(clip_id=clip,target_timestamp_us=target,saved_overlap=case,columns=list(table.columns),candidate_raw_boxes=candidates))
result=dict(status='RAW_METADATA_DIAGNOSTIC_NOT_A_CORRECTION',dataset_revision=pin,case_count=len(results),source_review_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases=results,limitations='Nearest raw boxes are diagnostic candidates. Interpolation, object identity and footprint origin still require review. No filtering or collision-rate adjustment.')
Path('/scratch/rvummad/week4-box-metadata-diagnostic.json').write_text(json.dumps(result,indent=2,default=str,allow_nan=False)+'\n')
print('Saved raw metadata for',len(results),'cases; no scoring changes.')
