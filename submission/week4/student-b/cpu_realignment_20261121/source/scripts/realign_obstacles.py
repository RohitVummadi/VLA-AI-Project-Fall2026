"""Rebuild obstacle alignment without changing saved ground-truth futures.

Use a fresh directory. The original export remains intact, including its
alignment evidence. Run in a CPU allocation with pinned dataset access.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from eval.obstacles import align_obstacles
from eval.collision import interpolate_track


def rebuild(source, output, avdi):
    source,output=Path(source),Path(output)
    revision=avdi.revision
    output.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',dataset_revision=revision,clips=0,obstacle_status_counts={},
                input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_sha256={})
    for function in (rebuild,align_obstacles,interpolate_track):
        path=Path(inspect.getfile(function))
        status['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    def save():
        (output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    try:
        seen=set()
        with source.open() as rows,(output/'ground_truth.jsonl').open('x') as stream:
            for line in rows:
                original=json.loads(line)
                clip=original['clip_id']
                if clip in seen or original['dataset_revision']!=revision:
                    raise ValueError('Duplicate clip or mismatched dataset revision')
                seen.add(clip)
                row={k:v for k,v in original.items() if not k.startswith('obstacle_')}
                try:
                    raw=avdi.get_clip_feature(clip,'obstacle.offline',maybe_stream=True)
                    if isinstance(raw,dict):raw=raw['obstacle.offline']
                    motion=avdi.get_clip_feature(clip,avdi.features.LABELS.EGOMOTION,maybe_stream=True)
                    row.update(align_obstacles(raw,motion,row['t0_us']))
                except Exception as error:
                    row.update(obstacle_status='unavailable',obstacle_error_type=type(error).__name__)
                assert {k:v for k,v in row.items() if not k.startswith('obstacle_')} == {
                    k:v for k,v in original.items() if not k.startswith('obstacle_')}
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                status['clips']+=1
                key=row['obstacle_status'];counts=status['obstacle_status_counts']
                counts[key]=counts.get(key,0)+1
                save()
        status['status']='complete'
    except BaseException:
        status['status']='interrupted'
        raise
    finally:save()
    return status


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ground-truth',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--revision',required=True)
    args=parser.parse_args()
    import physical_ai_av
    rebuild(args.ground_truth,args.output_dir,
            physical_ai_av.PhysicalAIAVDatasetInterface(revision=args.revision))
