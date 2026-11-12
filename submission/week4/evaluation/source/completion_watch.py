"""Watch the existing sweep and submit CPU work only for closed full attempts."""
import json,re,shlex,subprocess,time
from pathlib import Path
HOST='rvummad@slogin.palmetto.clemson.edu'
SSH=['ssh','-S','/tmp/vla-week4-ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',HOST]
P='/scratch/rvummad/student-a-setup/alpamayo1.5/.venv/bin/python'
state_path=Path('/tmp/week4-completion-watch-state.json')
state=json.loads(state_path.read_text()) if state_path.exists() else dict(submitted={},last_progress={})
def save():state_path.write_text(json.dumps(state,indent=2)+'\n')
def remote(command):
 r=subprocess.run(SSH+[command],text=True,capture_output=True,timeout=50)
 if r.returncode:raise RuntimeError(r.stderr[-500:])
 return r.stdout

def submit(key,script_args):
 wrapped='cd /home/rvummad/week4-recovery-code && PYTHONPATH=. '+shlex.join([P,*script_args])
 command=shlex.join(['sbatch','--parsable','--job-name=week4-closed-cpu','--partition=work1','--cpus-per-task=1','--mem=12G','--time=00:30:00','--output=/scratch/rvummad/week4-closed-cpu-%j.log','--wrap='+wrapped])
 job=remote(command).strip().splitlines()[-1].split(';')[0];assert job.isdigit()
 state['submitted'][key]=job;save();print(json.dumps(dict(event='cpu_submitted',configuration=key,job_id=job)),flush=True)
failures=0
while True:
 try:
  job_ids=['19752142','19752415',*state['submitted'].values()]
  code='''import json,subprocess\nfrom pathlib import Path\nr={}\nfor p in Path('/scratch/rvummad/week4-gpu/19752142/model1').glob('*.run.json'):\n try:x=json.loads(p.read_text())\n except json.JSONDecodeError:continue\n r[p.name.removesuffix('.run.json')]={k:x.get(k) for k in ('status','requested_clips','successful_clips','failures')}\nprint(json.dumps(dict(records=r,jobs=subprocess.check_output(['sacct','-j',IDS,'-X','-n','-P','--format=JobID,State'],text=True))))'''.replace('IDS',repr(','.join(job_ids)))
  result=json.loads(remote(P+' -c '+shlex.quote(code)));failures=0
  for stem,r in result['records'].items():
   progress=(r['status'],int(r.get('successful_clips',0))//50,r.get('failures'))
   if state['last_progress'].get(stem)!=list(progress):
    state['last_progress'][stem]=list(progress);save();print(json.dumps(dict(event='progress',configuration=stem,**r)),flush=True)
   if stem not in ('k16_t06','k16_t08','k16_t10'):continue
   closed=(r['status'] in ('complete','failed') and r['requested_clips']==300 and r['successful_clips']+r['failures']==300)
   if closed and stem not in state['submitted']:
    if r['status']=='complete':submit(stem,['/scratch/rvummad/week4_analyze_closed_model1.py',stem])
    else:submit(stem,['/scratch/rvummad/week4_closed_run_diagnostic.py','/scratch/rvummad/week4-gpu/19752142/model1/'+stem+'.jsonl','/scratch/rvummad/week4-model1-'+stem+'-conditional.json'])
   if stem=='k16_t08' and closed and 'annotation' not in state['submitted']:
    submit('annotation',['/scratch/rvummad/week4_freeze_annotation.py'])
  statuses=dict(line.split('|')[:2] for line in result['jobs'].splitlines() if '|' in line)
  for key,job in state['submitted'].items():
   status=statuses.get(job)
   if status and state.get('last_job_status',{}).get(job)!=status:
    state.setdefault('last_job_status',{})[job]=status;save();print(json.dumps(dict(event='cpu_status',configuration=key,job_id=job,status=status)),flush=True)
  terminal=lambda value:bool(value) and value.split()[0] in ('COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED')
  if terminal(statuses.get('19752142')) and terminal(statuses.get('19752415')) and all(terminal(statuses.get(j)) for j in state['submitted'].values()):
   print(json.dumps(dict(event='all_jobs_closed',jobs=statuses)),flush=True);break
 except Exception as e:
  failures+=1;print(json.dumps(dict(event='connection_or_watch_error',error=str(e),attempt=failures)),flush=True)
  if failures>=3:raise
 time.sleep(45)
