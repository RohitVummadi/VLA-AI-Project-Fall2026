"""Check near-rig tracks and official pinned metadata; never filter boxes."""
from pathlib import Path
import hashlib,json
import numpy as np
import physical_ai_av
from huggingface_hub import hf_hub_download
pin=Path('configs/dataset_revision.txt').read_text().strip()
avdi=physical_ai_av.PhysicalAIAVDatasetInterface(revision=pin)
source=Path('/scratch/rvummad/week4-box-metadata-diagnostic.json')
r=json.loads(source.read_text())
records=[]
for case in r['cases']:
 clip=case['clip_id'];candidate=case['candidate_raw_boxes'][0]['raw_row']
 table=avdi.get_clip_feature(clip,'obstacle.offline',maybe_stream=True)
 if isinstance(table,dict):table=table['obstacle.offline']
 track=table[(table['source']==candidate['source'])&(table['track_id'].astype(str)==str(candidate['track_id']))&(table['timestamp_us']>=5100000)&(table['timestamp_us']<=11500000)]
 assert len(track)>0
 coords=track[['center_x','center_y','center_z']].to_numpy()
 med=np.median(coords,axis=0)
 record=dict(clip_id=clip,source=candidate['source'],track_id=str(candidate['track_id']),class_name=candidate['label_class'],observations=len(track),first_timestamp_us=int(track['timestamp_us'].min()),last_timestamp_us=int(track['timestamp_us'].max()),reference_frames=sorted(track['reference_frame'].unique().tolist()),references_equal_observation_times=bool((track['timestamp_us']==track['reference_frame_timestamp_us']).all()),raw_center_median_xyz_m=med.tolist(),raw_center_min_xyz_m=coords.min(axis=0).tolist(),raw_center_max_xyz_m=coords.max(axis=0).tolist(),max_raw_xy_distance_from_track_median_m=float(np.linalg.norm(coords[:,:2]-med[:2],axis=1).max()))
 try:
  dimensions=avdi.get_clip_feature(clip,'vehicle_dimensions',maybe_stream=True)
  record['vehicle_dimensions']=dimensions.to_dict() if hasattr(dimensions,'to_dict') else dimensions
 except Exception as e:record['vehicle_dimensions_error_type']=type(e).__name__
 records.append(record)
try:
 card=Path(hf_hub_download('nvidia/PhysicalAI-Autonomous-Vehicles','README.md',repo_type='dataset',revision=pin))
 text=card.read_text();lines=text.splitlines()
 metadata=dict(revision=pin,sha256=hashlib.sha256(card.read_bytes()).hexdigest(),label_coordinate_documentation_found=any('local coordinate frame consistent' in line for line in lines),reference_frame_fields_explained=any('reference_frame_timestamp_us' in line for line in lines),vehicle_origin_metadata_mentioned=any('vehicle_dimensions' in line for line in lines))
except Exception as e:metadata=dict(error_type=type(e).__name__)
out=dict(status='INVESTIGATED_NOT_VALIDATED',dataset_revision=pin,cases=records,pinned_readme=metadata,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),hypothesis='A near-rig automobile track may represent ego self-labeling or a coordinate-convention issue. Not established identity; no spatial filtering, origin shift or collision adjustment is authorized by these diagnostics alone.',limitation='Three selected large-overlap cases only; not a population-level estimate.')
Path('/scratch/rvummad/week4-collision-followup.json').write_text(json.dumps(out,indent=2,default=str,allow_nan=False)+'\n')
print('Saved track stability and pinned-card metadata for3 cases. No scoring change.')
