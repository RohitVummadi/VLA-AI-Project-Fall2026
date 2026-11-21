"""Inspect one pinned real clip on a CPU compute node before GPU smoke tests."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def check_inputs(data):
    import torch
    frames=data['image_frames']
    if (not isinstance(frames,torch.Tensor) or frames.device.type!='cpu'
            or frames.dtype!=torch.uint8 or frames.ndim!=5 or tuple(frames.shape[:3])!=(4,4,3)):
        raise ValueError('Expected CPU uint8 images shaped (4,4,3,H,W)')
    cameras=data['camera_indices'].tolist()
    if cameras != [0,1,2,6]:raise ValueError('Unexpected camera order')
    timestamps=data['absolute_timestamps'].cpu().numpy()
    if timestamps.shape!=(4,4) or np.any(np.diff(timestamps,axis=1)<=0):
        raise ValueError('Expected four chronological frame timestamps per camera')
    if np.any(np.abs(timestamps[:,-1]-data['t0_us'])>100_000):
        raise ValueError('Last camera frame is not aligned near t0')
    history=data['ego_history_xyz'].cpu().numpy()
    future=data['ego_future_xyz'].cpu().numpy()
    if (history.shape!=(1,1,16,3) or future.shape!=(1,1,64,3)
            or not np.isfinite(history).all() or not np.isfinite(future).all()
            or not np.allclose(history[0,0,-1],0,atol=1e-4)):
        raise ValueError('Invalid ego-at-t0 history/future contract')
    return dict(shape=list(frames.shape),dtype=str(frames.dtype),camera_indices=cameras,
                timestamps_us=timestamps.tolist(),history_shape=list(history.shape),
                future_shape=list(future.shape),frame='ego_at_t0')


def main():
    import socket
    if 'login' in socket.gethostname().lower():raise RuntimeError('Use a CPU compute allocation')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    import physical_ai_av
    from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
    from PIL import Image, ImageDraw, ImageOps
    revision=Path('configs/dataset_revision.txt').read_text().strip()
    clip=Path('configs/week4_20_clips.txt').read_text().splitlines()[0]
    avdi=physical_ai_av.PhysicalAIAVDatasetInterface(revision=revision)
    if avdi.revision!=revision:raise ValueError('Resolved dataset revision differs')
    data=load_physical_aiavdataset(clip,avdi=avdi,t0_us=5100000)
    result=check_inputs(data)
    from scripts.extract_gt_intents import load_ground_truth
    fast=load_ground_truth(clip,5100000,avdi)
    for field in ('ego_history_xyz','ego_future_xyz','ego_history_rot','ego_future_rot'):
        if not np.allclose(fast[field],data[field].cpu().numpy(),atol=1e-5):
            raise ValueError('Egomotion-only export differs from official loader: '+field)
    result['egomotion_only_loader_matches_official']=True
    a.output_dir.mkdir(parents=True,exist_ok=False)
    Image.fromarray(data['image_frames'][1,-1].permute(1,2,0).numpy()).save(a.output_dir/'front_t0.png')
    from sampling.perturb_adapter import perturb_image_frames
    from sampling.common import clip_seed
    frames=data['image_frames'];original=frames.numpy().copy()
    grid=Image.new('RGB',(1280,780),'white');draw=ImageDraw.Draw(grid)
    image_hashes={}
    image_seed=clip_seed(4420,clip)
    for i,condition in enumerate(('clean','gaussian_noise','darkening','fog')):
        changed=frames if condition=='clean' else perturb_image_frames(frames,data['camera_indices'],condition,2,image_seed)
        assert changed.shape==frames.shape and changed.dtype==frames.dtype
        image_hashes[condition]=hashlib.sha256(changed.numpy().tobytes()).hexdigest()
        tile=Image.fromarray(changed[1,-1].permute(1,2,0).numpy())
        x,y=(i%2)*640,(i//2)*390
        draw.text((x+8,y+8),condition,fill='black')
        grid.paste(ImageOps.contain(tile,(640,360)),(x,y+30))
    if not np.array_equal(original,frames.numpy()):raise ValueError('Perturbation mutated clean loader images')
    grid.save(a.output_dir/'model_boundary_grid.png')
    result.update(model_boundary_image_sha256=image_hashes,perturbation_seed=image_seed,
                  grid_camera_index=1,grid_frame_timestamp_us=int(data['absolute_timestamps'][1,-1]))
    result.update(clip_id=clip,dataset_revision=revision,
                  loader_source_sha256=hashlib.sha256(Path(__import__('inspect').getfile(load_physical_aiavdataset)).read_bytes()).hexdigest(),
                  model_preprocessing_status='Requires GPU smoke test')
    def schema(value):
        if hasattr(value,'columns'):
            return dict(columns=[str(c) for c in value.columns],index_names=[str(n) for n in value.index.names],
                        dtypes={str(k):str(v) for k,v in value.dtypes.items()},rows=len(value),
                        sample=value.head(2).reset_index().to_json(orient='records'))
        if isinstance(value,dict):return {str(k):schema(v) for k,v in value.items()}
        return dict(type=type(value).__name__)
    try:
        result['obstacle_schema']=schema(avdi.get_clip_feature(clip,'obstacle.offline',maybe_stream=True))
    except Exception as error:
        result['obstacle_schema_error_type']=type(error).__name__
    (a.output_dir/'input_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
