"""Cache clean CPU loader inputs before perturbation and model preprocessing."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

FIELDS=('image_frames','camera_indices','ego_history_xyz','ego_history_rot',
        'absolute_timestamps','relative_timestamps')


def validate(arrays):
    images=arrays['image_frames']
    if images.dtype!=np.uint8 or images.ndim!=5 or images.shape[:3]!=(4,4,3) or min(images.shape)<1:
        raise ValueError('Invalid cached RGB camera layout')
    if not np.array_equal(arrays['camera_indices'],[0,1,2,6]):raise ValueError('Invalid cached camera order')
    shapes={'ego_history_xyz':(1,1,16,3),'ego_history_rot':(1,1,16,3,3),
            'absolute_timestamps':(4,4),'relative_timestamps':(4,4)}
    for field,shape in shapes.items():
        if arrays[field].shape!=shape or not np.isfinite(arrays[field]).all():
            raise ValueError('Invalid cached '+field)
    if np.any(np.diff(arrays['absolute_timestamps'],axis=1)<=0):raise ValueError('Invalid cached timestamps')


def load_or_decode(loader, clip, t0_us, avdi, maybe_stream, directory, identity):
    """Do not cache future ground truth, perturbed images, tokens or model outputs."""
    if directory is None:
        return loader(clip,t0_us=t0_us,avdi=avdi,maybe_stream=maybe_stream),None,False
    import torch
    settings=dict(schema=1,clip_id=clip,t0_us=t0_us,**identity)
    metadata=json.dumps(settings,sort_keys=True,separators=(',',':'))
    key=hashlib.sha256(metadata.encode()).hexdigest()
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/(key+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as archive:
            if set(archive.files)!=set(FIELDS)|{'metadata'} or str(archive['metadata'])!=metadata:
                raise ValueError('Decoded cache metadata mismatch')
            arrays={field:archive[field] for field in FIELDS}
        validate(arrays)
        data={field:torch.from_numpy(value) for field,value in arrays.items()}
        data.update(clip_id=clip,t0_us=t0_us)
        return data,key,True
    data=loader(clip,t0_us=t0_us,avdi=avdi,maybe_stream=maybe_stream)
    if data['clip_id']!=clip or data['t0_us']!=t0_us:raise ValueError('Loader returned the wrong clip/time')
    arrays={field:(data[field].detach().cpu().numpy() if hasattr(data[field],'detach') else np.asarray(data[field]))
            for field in FIELDS}
    validate(arrays)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=directory,suffix='.npz',delete=False) as stream:
            temporary=Path(stream.name)
            np.savez(stream,metadata=np.asarray(metadata),**arrays)
            stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    return data,key,False
