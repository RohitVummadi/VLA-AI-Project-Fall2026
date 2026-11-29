"""CPU-only Week4 Student B handoff from immutable Student A archives.

Incomplete configurations are evaluated on the intersection of valid default,
valid K-candidate and dev GT clip IDs. They remain conditional diagnostics.
No new sampling, imputation, recovery, test evaluation or human review.
"""
import csv,hashlib,io,json,subprocess,tarfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from eval.student_b_headroom import evaluate,load_rows,read_dev

ROOT=Path(__file__).resolve().parents[1]
REF='14ed63ae55d81608b9056325ae66f7f96df7095c'

def git_blob(path):
 return subprocess.check_output(['git','show',REF+':'+path],cwd=ROOT)

def write_csv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 out=ROOT/'output/week4/student_b_final';out.mkdir(parents=True,exist_ok=True)
 data=ROOT/'data/week4';data.mkdir(exist_ok=True)
 manifest=read_dev();pin=(ROOT/'configs/dataset_revision.txt').read_text().strip()
 gt={c:r[0] for c,r in load_rows(data/'dev_gt.jsonl',manifest,pin).items()}
 specs=[('recovery-model1-k1-complete.tar.gz',{'k1_t06.jsonl':'model1_default.jsonl'}),
 ('recovery-model1-k16-t06-complete.tar.gz',{'k16_t06.jsonl':'model1_t06_k16.jsonl'}),
 ('recovery-model1-k16-t08-closed-attempt.tar.gz',{'k16_t08.jsonl':'model1_t08_k16.jsonl'}),
 ('recovery-final-closed-attempts.tar.gz',{'model1/k16_t10.jsonl':'model1_t10_k16.jsonl'}),
 ('recovery-k1-failed-attempt.tar.gz',{'week4-gpu/19752142/model15/k1_t06.jsonl':'model15_default.jsonl'}),
 ('recovery-k16-t06-closed-attempt.tar.gz',{'k16_t06.jsonl':'model15_t06_k16.jsonl'}),
 ('recovery-model15-remaining-closed-attempts.tar.gz',{'k16_t08.jsonl':'model15_t08_k16.jsonl','k16_t10.jsonl':'model15_t10_k16.jsonl','k32_t10.jsonl':'model15_t10_k32.jsonl'})]
 provenance=[]
 for archive,mapping in specs:
  raw=git_blob('submission/week4/evidence/'+archive)
  with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
   for member,filename in mapping.items():
    payload=tar.extractfile(member).read();(data/filename).write_bytes(payload)
    provenance.append(dict(archive=archive,archive_sha256=hashlib.sha256(raw).hexdigest(),member=member,
       destination=filename,sha256=hashlib.sha256(payload).hexdigest()))
 print('Extracted saved predictions',flush=True)
 def read(filename,k):
  groups={}
  for line in (data/filename).open(encoding='utf-8'):
   r=json.loads(line);c=r['clip_id'];assert c in manifest
   assert r['dataset_revision']==pin and r['frame']=='ego_at_t0' and r['time_step_s']==.1
   assert r['t0_us']==int(manifest[c]['t0_us']) and r.get('base_seed',r.get('seed'))==42
   assert r['top_p']==.98 and not r['cuda_graph'] and r.get('perturbation') is None
   assert isinstance(r['reasoning_text'],str) and r['reasoning_text'].strip()
   a=np.asarray(r['trajectory']);assert a.shape==(64,3) and np.isfinite(a).all()
   groups.setdefault(c,[]).append(r)
  for c,rows in groups.items():
   assert sorted(r['sample_id'] for r in rows)==list(range(k))
  return groups
 defaults={m:read(m+'_default.jsonl',1) for m in ('model1','model15')}
 namespace={'__name__':'archived_collision'}
 exec(compile(git_blob('eval/collision.py'),'archived_collision.py','exec'),namespace)
 overlap=namespace['overlaps_many'];collision_cache={}
 def collision(c,row,key):
  cache_key=(c,key,row['sample_id'])
  if cache_key in collision_cache:return collision_cache[cache_key]
  yaw=namespace['trajectory_headings'](row['trajectory_rotation']);path=np.asarray(row['trajectory'])
  flag=False
  for point,heading,boxes in zip(path,yaw,gt[c]['obstacle_boxes_by_time']):
   assert boxes is not None
   if len(boxes) and overlap([*point[:2],heading,4.8,2.],np.asarray(boxes)).any():flag=True;break
  collision_cache[cache_key]=float(flag);return float(flag)
 summaries=[];all_records=[];collision_rows=[];exclusions=[]
 configurations=[('model1',.6,16),('model1',.8,16),('model1',1.,16),('model15',.6,16),('model15',.8,16),('model15',1.,16),('model15',1.,32)]
 for model,temp,k in configurations:
  code=f'{model}_t{int(round(temp*10)):02d}_k{k}';samples=read(code+'.jsonl',k)
  ids=sorted(set(samples)&set(defaults[model])&set(gt))
  subset={c:manifest[c] for c in ids};truth={c:[gt[c]] for c in ids};base={c:defaults[model][c] for c in ids};cand={c:samples[c] for c in ids}
  records,summary,per_clip=evaluate(subset,truth,base,cand)
  complete=len(ids)==300
  summary.update(configuration=code,matched_dev_clips=len(ids),requested_dev_clips=300,
    saved_candidate_clips=len(samples),saved_default_clips=len(defaults[model]),
    scope='full_dev' if complete else 'conditional_on_valid_matched_clips_NOT_full_dev',
    excluded_clip_ids=sorted(set(manifest)-set(ids)),dataset_revision=pin)
  directory=out/code;directory.mkdir(exist_ok=True)
  write_csv(directory/'headroom.csv',records);write_csv(directory/'per_clip.csv',per_clip)
  (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
  for c in sorted(set(manifest)-set(ids)):
   exclusions.append(dict(configuration=code,clip_id=c,missing_default=c not in defaults[model],missing_candidates=c not in samples))
  for row in records:all_records.append(dict(configuration=code,scope=summary['scope'],**row))
  eligible=[c for c in ids if gt[c]['obstacle_status']=='complete'];values={'default':[],'random':[],'oracle':[],'ground_truth':[]}
  for i,c in enumerate(ids):
   if c not in eligible:continue
   rows=sorted(samples[c],key=lambda r:r['sample_id']);a=np.array([r['trajectory'] for r in rows]);truth_array=np.asarray(gt[c]['trajectory'])
   errors=np.linalg.norm(a[...,:2]-truth_array[None,:,:2],axis=-1).mean(axis=1);best=int(np.argmin(errors))
   draws=np.random.default_rng(42+i).integers(k,size=10)
   values['default'].append(collision(c,defaults[model][c][0],model+'_default'))
   values['oracle'].append(collision(c,rows[best],code))
   values['random'].append(float(np.mean([collision(c,rows[j],code) for j in draws])))
   values['ground_truth'].append(collision(c,dict(trajectory=gt[c]['trajectory'],trajectory_rotation=gt[c]['trajectory_rotation'],sample_id=0),'gt'))
  for method,v in values.items():
   collision_rows.append(dict(configuration=code,method=method,n=len(v),rate=float(np.mean(v)),
       status='UNVALIDATED_OVERLAP_DIAGNOSTIC',matched_prediction_clips=len(ids)))
  summary['collision_diagnostic']={'eligible_clips':len(eligible),'status':'UNVALIDATED_OVERLAP_DIAGNOSTIC'}
  summaries.append(summary)
  fig,axes=plt.subplots(1,2,figsize=(11,4))
  for ax,metric in zip(axes,['ade_6.4s','fde_6.4s']):
   for method in ('default','random','oracle'):
    rows=[r for r in records if r['stratum']=='all' and r['metric']==metric and r['method']==method]
    ax.plot([r['k'] for r in rows],[r['mean_m'] for r in rows],marker='o',label=method)
   ax.set(xlabel='K',ylabel=metric+' (m)',xticks=sorted(set(r['k'] for r in records)));ax.legend();ax.grid(alpha=.25)
  fig.suptitle(code+f' | N={len(ids)}/300 | '+('full dev' if complete else 'conditional diagnostic'))
  fig.tight_layout();fig.savefig(directory/'oracle_curves.png',dpi=160);plt.close(fig)
  print(code,'matched',len(ids),'collision eligible',len(eligible),flush=True)
 write_csv(out/'all_headroom.csv',all_records);write_csv(out/'unvalidated_overlap_rates.csv',collision_rows);write_csv(out/'excluded_clips.csv',exclusions)
 (out/'all_summaries.json').write_text(json.dumps(summaries,indent=2)+'\n')
 (out/'input_provenance.json').write_text(json.dumps(dict(source_commit=REF,archives=provenance),indent=2)+'\n')
 # Prepare authoritative Student D deliverables without claiming human review.
 shared=out/'shared_extractor';shared.mkdir(exist_ok=True)
 for src,name in [('configs/gt_intents.csv','gt_intents.csv'),('configs/gt_intents.provenance.json','gt_intents.provenance.json'),
   ('submission/week4/human-review/Student_D_Review_Package.zip','Student_D_Review_Package.zip'),
   ('submission/week4/report-inputs/calibration/reviewer1.csv','reviewer1.csv'),('submission/week4/report-inputs/calibration/reviewer2.csv','reviewer2.csv'),
   ('eval/reports/week4/real_turn_only_disagreements.csv','turn_only_disagreements.csv')]:
  (shared/name).write_bytes(git_blob(src))
 report=['# Owen â€” Week 4 Student B handoff','',
 '## Key numbers','',
 '| Configuration | Matched dev clips | Default ADE6.4 (m) | Random ADE6.4 (m) | Oracle ADE6.4 (m) | Reduction, 95% CI | Scope |',
 '|---|---:|---:|---:|---:|---|---|']
 for s in summaries:
  code=s['configuration'];k=max(x['k'] for x in s['headroom']);r=[r for r in all_records if r['configuration']==code and r['stratum']=='all' and r['k']==k and r['metric']=='ade_6.4s']
  vals={x['method']:x['mean_m'] for x in r};h=s['headroom'][-1];lo,hi=h['ci95_percent']
  report.append(f"| {code} | {s['matched_dev_clips']} | {vals['default']:.5f} | {vals['random']:.5f} | {vals['oracle']:.5f} | {h['reduction_percent']:.2f}% [{lo:.2f}, {hi:.2f}] | {s['scope']} |")
 report += ['',
 '**Instructor check (a): unestablished.** No Alpamayo 1.5 configuration has all 300 valid matched dev clips, and no best temperature is selected from conditional survivor results. All requested attempts exist, but complete K groups are missing. Zach reports no recovery is planned. Missing evidence is not a numerical failure of the headroom threshold.',
 '', '## Evaluation method', '',
 'Used saved clean predictions from Student A commit '+REF+' and the pinned dataset. No model runs, synthetic replacements or test trajectories were used. Each configuration uses the intersection of valid baseline, complete K-candidate groups and dev GT. The same matched clips are used for all methods, horizons and K prefixes within a configuration. Default baselines can therefore differ between configurations.',
 'ADE/FDE are planar meters at 1, 3 and 6.4s. Random-of-K averages ten uniform draws per clip, seeded by 42 plus sorted clip index. The ADE6.4 oracle uses the same chosen candidate at every horizon; ties choose the first sample ID. K curves use saved prefixes 1,2,4,8,16 and 32 where available. Relative reductions use paired clip-bootstrap intervals (5,000 resamples, seed 42). Stop/decelerate and turn/lane-change strata overlap; neither excludes both flags.',
 '**Limitations:** Failed outputs may be nonrandom. Conditional intervals quantify sampling uncertainty only among retained clips, not missing-output bias. They do not establish full-dev performance, cross-model superiority or best temperature. Clip bootstrap assumes independent clips.',
 '', '## Collision proxy', '',
 'The 4.8x2.0m rig-centered footprint overlaps autogenerated logged futures on 5/242 fully covered GT dev clips (2.07%); 33 partial and 25 unavailable clips are excluded. Raw-frame controls confirm all five before interpolation or t0 transformation. Five timestamped camera images were inspected; two show nearby trucks, while the near-origin automobile identities remain unconfirmed. No filtering, footprint shifts or threshold changes were applied.',
 'unvalidated_overlap_rates.csv contains default, ten-draw random, oracle and matched GT overlap diagnostics for each configuration, using recorded rotations. Oracle candidates match the ADE6.4 headroom choice; the collision subset retains only complete box coverage. These are requested computations with an explicit failed validation gate, not validated collision accuracy.',
 '**Limitations:** Reference/label identity is unresolved; planar autogenerated non-reactive boxes and a centered rig footprint can produce false overlaps. Model rates must remain diagnostic pending provider/calibration evidence.',
 '', '## Frozen failure threshold', '',
 'Failure is planar ADE6.4 > 2.95m; equality is not failure. Model-1 default dev calibration gives 60/300=20%, while 2.0m gives 103/300=34.33%. The rounded 80th percentile retains the same labels as 2.947481819330422m. Keep the threshold fixed for future evaluation; do not retune it on test or per model/selector. See configs/failure_threshold.json and output/week4/failure_threshold.',
 '**Limitations:** Calibrated only on the available model-1 baseline; not a safety or collision boundary.',
 '', '## Shared Student D handoff', '',
 'shared_extractor contains the archived 1,300-row gt_intents CSV/provenance, 30-example human-review packet, two reviewer sheets and turn-disagreement list. These are provisional labels, not completed human validation. Both Owen and Adeniyi must independently review all 30 examples, reconcile judgments, finalize thresholds with reasons, and rerun affected extraction if rules change. Existing archived checks report 100% longitudinal agreement and 98.92% turn-only joint agreement (14 disagreements); including lane changes yields 87% joint agreement (169 disagreements). Agreement with split flags is not human accuracy.',
 '**Limitations:** Final thresholds, reviewed labels and the named Owen/Adeniyi division of extractor implementation cannot be asserted until both owners supply their decisions and contribution statements.',
 '', '## Contribution and GPU accounting', '',
 'This handoff recomputes Owen Student B evaluation on the teamâ€™s saved predictions: headroom, conditional K/horizon/strata analysis, uncertainty, dev collision investigation/diagnostics, threshold configuration and reproducibility records. Sampling and archived GT/extractor outputs retain their source-branch credit. No GPU allocation was used for these local CPU analyses (0 new GPU-hours); this is not a claim about all of Owenâ€™s other Week4 work. Team-wide accounting remains with Rohit and requires each ownerâ€™s actual allocations.',
 '', '## Completion status', '',
 '- Completed all reproducible CPU analyses supported by the saved files, including partial configurations with explicit exclusions.',
 '- Full 300-dev comparisons for seven configurations remain unavailable; no recovery or imputation was performed.',
 '- Collision sanity was investigated and did not pass; diagnostic model overlap rates are provided without validation claims.',
 '- Independent human extractor review/adjudication, source-owner contribution confirmation, instructor acceptance of missing-output scope, and final team report/publication remain outstanding.',
 '', 'All per-clip scores, aggregate horizon/strata tables, K curves, exclusions and source hashes accompany this handoff.']
 text='\n'.join(report)+'\n';(out/'OWEN_WEEK4_HANDOFF.md').write_text(text,encoding='utf-8')
 nbpath=ROOT/'configs/week4.ipynb';nb=json.loads(nbpath.read_text(encoding='utf-8'))
 nb['cells']=[c for c in nb['cells'] if not c.get('id','').startswith('student-b-final')]
 nb['cells'].append(dict(cell_type='markdown',metadata={},id='student-b-final-handoff',source=text.splitlines(True)))
 code='''final_dir = ROOT / "output/week4/student_b_final"
headroom_all = pd.read_csv(final_dir / "all_headroom.csv")
display(headroom_all[(headroom_all.stratum == "all") & (headroom_all.metric == "ade_6.4s")])
print("Collision numbers below are UNVALIDATED overlap diagnostics.")
display(pd.read_csv(final_dir / "unvalidated_overlap_rates.csv"))
'''
 nb['cells'].append(dict(cell_type='code',metadata={},id='student-b-final-results-viewer',execution_count=None,outputs=[],source=code.splitlines(True)))
 nbpath.write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
 print('Saved Student B handoff',flush=True)

if __name__=='__main__':main()
