"""Evaluate the completed300-dev K1 baseline; do not claim headroom at K1."""
from pathlib import Path
import hashlib,json,tarfile
from sampling.benchmark import load_observations
from sampling.sample import source_digest
from eval.headroom import read_dev_manifest,read_jsonl,dev_ground_truth,evaluate
path=Path('/scratch/rvummad/week4-gpu/19752142/model1/k1_t06.jsonl')
gtpath=Path('/scratch/rvummad/week4-aligned-ground-truth/ground_truth.jsonl')
out=Path('/scratch/rvummad/week4-r1-k1-baseline');out.mkdir(exist_ok=False)
run,metrics=load_observations(path,1)
manifest=read_dev_manifest('configs/splits/dev.csv');ids={r['clip_id'] for r in manifest}
assert set(run['clip_ids'])==ids and len(ids)==run['successful_clips']==300 and run['failures']==0
assert run['dataset_revision']==Path('configs/dataset_revision.txt').read_text().strip()
assert run['sampling_python_source_sha256']==source_digest(Path('sampling'))
saved=read_jsonl(path);all_gt=read_jsonl(gtpath);truth=dev_ground_truth(all_gt,manifest)
assert len(truth)==300
result=evaluate(saved,saved,truth,manifest)
strata={name:dict(clips=s['clips'],metrics=s['methods']['default_single_sample']) for name,s in result['curves'][0]['strata'].items()}
per_clip=[dict(clip_id=r['clip_id'],metrics=r['methods']['default_single_sample']) for r in result['per_clip']]
summary=dict(status='COMPLETE_K1_BASELINE_ONLY',model='1',k=1,temperature=.6,requested_clips=300,successful_clips=300,failed_clips=0,strata=strata,per_clip=per_clip,failure_threshold_proposal=result['failure_threshold'],run=run,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,path.with_suffix('.run.json'),gtpath,Path('configs/splits/dev.csv'),Path('eval/headroom.py'),Path('eval/metrics.py'))},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),ground_truth_source_clips=len(all_gt),ground_truth_evaluated_clips=300,scope='Requested full300-dev K1 baseline only. No K>1,headroom,model comparison or collision claim. Test futures were not evaluated. Threshold is a proposal for review, not frozen.')
(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
with tarfile.open(out/'raw-attempt.tar.gz','w:gz') as tar:
 for suffix in ('.jsonl','.run.json','.metrics.jsonl','.errors.jsonl','.log'):
  f=path.with_suffix(suffix);tar.add(f,arcname=f.name)
print(json.dumps(dict(status=summary['status'],strata=strata)))
print('archive_sha256',hashlib.sha256((out/'raw-attempt.tar.gz').read_bytes()).hexdigest())
