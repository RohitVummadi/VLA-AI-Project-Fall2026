"""Audit one closed original-model configuration with the existing evaluators."""
from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
from scripts.evaluate_week4 import complete
stem=sys.argv[1]
assert stem in ('k16_t06','k16_t08','k16_t10')
root=Path('/scratch/rvummad/week4-gpu/19752142/model1')
samples=root/(stem+'.jsonl');baseline=root/'k1_t06.jsonl'
out=Path('/scratch/rvummad/week4-closed-model1-'+stem);out.mkdir(exist_ok=False)
status=dict(status='auditing',configuration=stem,scope='Full300-dev complete-pair evaluation. Parser/extractor and confidence threshold remain provisional; collision proxy unvalidated.',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
def save():(out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 complete(samples,16,300);complete(baseline,1,300)
 freeze=json.loads(Path('configs/parser_v3_candidate.json').read_text())
 assert hashlib.sha256(Path('parsing/intent.py').read_bytes()).hexdigest()==freeze['parser_sha256']
 assert hashlib.sha256(Path('parsing/annotation_guidelines.md').read_bytes()).hexdigest()==freeze['guidelines_sha256']
 status['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (samples,samples.with_suffix('.run.json'),baseline,baseline.with_suffix('.run.json'),Path('eval/headroom.py'),Path('eval/selection_results.py'))};save()
 def run(label,module,*args):
  with (out/(label+'.log')).open('x') as log:
   subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True,stdout=log,stderr=subprocess.STDOUT)
 gt=Path('/scratch/rvummad/week4-aligned-ground-truth/ground_truth.jsonl')
 run('diversity','sampling.diversity',samples,'--parser',freeze['parser'],'--output',out/('diversity_model1_'+stem+'.json'))
 headroom=out/('headroom_model1_'+stem+'.json')
 run('headroom','eval.headroom','--samples',samples,'--default',baseline,'--ground-truth',gt,'--output',headroom)
 proposal=json.loads(headroom.read_text())['failure_threshold']
 threshold=2. if .15<=proposal['starting_failure_rate']<=.30 else proposal['proposed_dev_only_threshold_m']
 status['confidence_failure_threshold_m']=threshold;status['threshold_status']='dev_proposal_not_frozen';save()
 run('selection','eval.selection_results','--samples',samples,'--default',baseline,'--ground-truth',gt,'--parser',freeze['parser'],'--parser-sha256',freeze['parser_sha256'],'--failure-threshold',threshold,'--output',out/('selection_model1_'+stem+'.json'))
 status['status']='complete_provisional';save()
 with tarfile.open(out/'raw-attempt.tar.gz','w:gz') as tar:
  for suffix in ('.jsonl','.run.json','.metrics.jsonl','.errors.jsonl','.log'):
   p=samples.with_suffix(suffix);tar.add(p,arcname=p.name)
 status['raw_archive_sha256']=hashlib.sha256((out/'raw-attempt.tar.gz').read_bytes()).hexdigest();save()
 print(json.dumps(status))
except BaseException as e:
 status.update(status='failed',error_type=type(e).__name__,error=str(e));save();raise
