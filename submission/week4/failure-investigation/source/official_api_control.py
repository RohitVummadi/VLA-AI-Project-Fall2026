"""One-clip direct official API versus wrapper control, outside the formal sweep."""
import hashlib,json,os,re,subprocess
from pathlib import Path
import numpy as np
import torch
from sampling.sample import Runner,parser,seed_all
from sampling.common import clip_seed,native,encode_row
from sampling.decoded_cache import load_or_decode
job=os.environ['SLURM_JOB_ID']
output=Path('/scratch/rvummad/week4-official-control-'+job);output.mkdir(exist_ok=False)
report=dict(status='starting',job_id=job,scope='Single saved failing dev clip; direct API and wrapper share the installed official model instance, seed, inputs, attention and sampling settings. Diagnostic only, not a replacement experiment.',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
def save():(output/'result.json').write_text(json.dumps(native(report),indent=2,allow_nan=False)+'\n')
save()
try:
 cpu=json.loads(Path('/scratch/rvummad/week4-failure-input-check.json').read_text());assert cpu['status']=='CPU_CHECKS_PASSED'
 lines=subprocess.check_output(['sacct','-u','rvummad','-S','2026-11-06','-X','-n','-P','--format=JobID,State,ElapsedRaw,TimelimitRaw,AllocTRES,ReqTRES'],text=True).splitlines()
 reservations=[]
 for line in lines:
  jid,state,elapsed,limit,allocated,requested=line.split('|')[:6]
  active=state in ('RUNNING','PENDING','CONFIGURING','COMPLETING','SUSPENDED')
  match=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',allocated or (requested if active else ''))
  if not match:continue
  count=int(match.group(1));seconds=int(limit)*60 if active else int(elapsed)
  reservations.append(dict(job_id=jid,state=state,gpus=count,reserved_or_actual_seconds=seconds*count))
 assert any(r['job_id']==job and r['reserved_or_actual_seconds']==300 for r in reservations)
 assert any(r['job_id']=='19752142' for r in reservations)
 maximum=sum(r['reserved_or_actual_seconds'] for r in reservations)
 report.update(budget_reservations=reservations,maximum_gpu_seconds=maximum,budget_gpu_seconds=36000)
 save();assert maximum<=36000,'GPU allocation budget would be exceeded'
 record=json.loads(Path('/scratch/rvummad/week4-gpu/19752142/model15/k1_t06.run.json').read_text())
 clip='a5c6020d-f712-42d2-a924-3f5175baf852';seed=clip_seed(42,clip)
 args=parser().parse_args(['--model','1.5','--clip-ids',clip,'--k','1','--temperature','.6','--seed','42','--model-revision',record['model_revision_resolved'],'--decoded-cache-dir','/scratch/rvummad/week4-decoded-cache','--output',str(output/'unused.jsonl')])
 runner=Runner(args)
 from sampling.sample import source_digest
 assert source_digest(Path('sampling'))==record['sampling_python_source_sha256']
 assert torch.cuda.device_count()==1 and torch.cuda.get_device_properties(0).total_memory>=75*1024**3
 report.update(clip_id=clip,seed=seed,model_metadata=runner.metadata,generation_config_before=runner.model.vlm.generation_config.to_dict())
 identity=dict(dataset_revision=runner.avdi.revision,upstream_source_sha256=runner.metadata['upstream_python_source_sha256'],software_versions=runner.metadata['software_versions'])
 data,key,hit=load_or_decode(runner.loader,clip,args.t0_us,runner.avdi,True,args.decoded_cache_dir,identity);assert hit
 messages=runner.helper.create_message(frames=data['image_frames'].flatten(0,1),camera_indices=data['camera_indices'])
 tokenized=runner.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,continue_final_message=True,return_dict=True,return_tensors='pt')
 inputs=runner.helper.to_device(dict(tokenized_data=tokenized,ego_history_xyz=data['ego_history_xyz'],ego_history_rot=data['ego_history_rot']),'cuda')
 original=runner.model.vlm.generate;captures=[]
 def capture(*positional,**keywords):
  result=original(*positional,**keywords)
  boundary=keywords['input_ids'].shape[-1]
  ids=result.sequences[:,boundary:].detach().cpu()
  captures.append(dict(token_count=ids.shape[-1],generated_text=runner.model.tokenizer.batch_decode(ids,skip_special_tokens=False),generated_ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest()))
  return result
 runner.model.vlm.generate=capture
 seed_all(seed,torch,np,False)
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  xyz,rot,extra=runner.model.sample_trajectories_from_data_with_vlm_rollout(data=inputs,top_p=.98,temperature=.6,num_traj_samples=1,num_traj_sets=1,max_generation_length=256,return_extra=True)
 stock_xyz=xyz.detach().cpu();stock_rot=rot.detach().cpu();stock_cot=str(extra['cot'][0,0,0])
 report['direct_api']=dict(capture=captures[0],cot=stock_cot,trajectory_marker_present='<|traj_future_start|>' in captures[0]['generated_text'][0]);save()
 rows,metrics=runner.run_clip(clip,seed,warmup=0)
 report['wrapper']=dict(capture=captures[1],cot=rows[0]['reasoning_text'],metrics=metrics)
 report['generated_tokens_equal']=captures[0]['generated_ids_sha256']==captures[1]['generated_ids_sha256']
 report['cot_equal']=stock_cot==rows[0]['reasoning_text']
 report['trajectory_equal']=torch.equal(stock_xyz[0,0,0],rows[0]['trajectory'].detach().cpu())
 report['rotations_equal']=torch.equal(stock_rot[0,0,0],rows[0]['trajectory_rotation'].detach().cpu())
 (output/'raw_wrapper_return.json').write_text(json.dumps(native(rows),indent=2,allow_nan=False)+'\n')
 np.savez(output/'direct_api_trajectory.npz',xyz=stock_xyz.numpy(),rot=stock_rot.numpy())
 try:encode_row(rows[0]);report['wrapper_row_valid']=True
 except ValueError as e:report.update(wrapper_row_valid=False,validation_error=str(e))
 assert report['generated_tokens_equal'] and report['cot_equal'] and report['trajectory_equal'] and report['rotations_equal'],'Direct API and wrapper diverged; investigate before attributing failure'
 report['status']='CONTROL_PASSED';save()
 print(json.dumps({k:report[k] for k in ('status','generated_tokens_equal','cot_equal','trajectory_equal','rotations_equal','wrapper_row_valid','maximum_gpu_seconds')}))
except BaseException as e:
 report.update(status='CONTROL_FAILED',error_type=type(e).__name__,error=str(e));save();raise
