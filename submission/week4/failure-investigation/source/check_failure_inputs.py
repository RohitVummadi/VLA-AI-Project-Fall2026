"""CPU-only comparison of fresh official data and the actual clean-input cache."""
import hashlib,inspect,json,subprocess
from pathlib import Path
import torch
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
import physical_ai_av
from alpamayo1_5 import helper
from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
from alpamayo1_5.models.token_utils import extract_between_special_tokens
from sampling.decoded_cache import FIELDS,load_or_decode
from scripts.inspect_real_inputs import check_inputs
run=json.loads(Path('/scratch/rvummad/week4-gpu/19752142/model15/k1_t06.run.json').read_text())
output=Path('/scratch/rvummad/week4-failure-input-check.json')
assert not output.exists()
avdi=physical_ai_av.PhysicalAIAVDatasetInterface(revision=run['dataset_revision'])
identity=dict(dataset_revision=run['dataset_revision'],upstream_source_sha256=run['upstream_python_source_sha256'],software_versions=run['software_versions'])
config=Alpamayo1_5.config_class.from_pretrained(run['model_source'],revision=run['model_revision_resolved'])
# The official factory reads config only and does not allocate model weights.
tokenizer=Alpamayo1_5._build_tokenizer(None,config)
assert tokenizer.traj_token_start_idx==config.traj_token_start_idx
processor=helper.get_processor(tokenizer)
results=[]
for clip in ('a5c6020d-f712-42d2-a924-3f5175baf852','002640b7-58f6-4381-ae67-3de981fbcbae'):
 cached,key,hit=load_or_decode(load_physical_aiavdataset,clip,5100000,avdi,True,'/scratch/rvummad/week4-decoded-cache',identity)
 assert hit,'Expected an existing cache entry from the closed attempt'
 fresh=load_physical_aiavdataset(clip,t0_us=5100000,avdi=avdi,maybe_stream=True)
 shape=check_inputs(fresh)
 assert all(torch.equal(fresh[field],cached[field]) for field in FIELDS)
 def tokens(data):
  messages=helper.create_message(frames=data['image_frames'].flatten(0,1),camera_indices=data['camera_indices'])
  assert messages[-1]['content'][0]['text']=='<|cot_start|>'
  return processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,continue_final_message=True,return_dict=True,return_tensors='pt')
 direct=tokens(fresh);wrapped=tokens(cached)
 assert set(direct)==set(wrapped)
 assert all(torch.equal(direct[k],wrapped[k]) for k in direct)
 results.append(dict(clip_id=clip,cache_hit=hit,cache_key=key,fields_equal=list(FIELDS),input_contract=shape,processor_outputs_equal=True,processor_fields={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()) for k,v in direct.items()}))
raw=json.loads(Path('/scratch/rvummad/week4-generation-diagnostic/results.json').read_text())
checks=[]
for r in raw:
 text=r['generated_text'][0]
 extracted=extract_between_special_tokens(['<|cot_start|>'+text],'cot')[0]
 assert extracted=='' and '<|cot_end|>' not in text and '<|traj_future_start|>' not in text
 checks.append(dict(cap=r['max_generation_length'],generated_tokens=r['generated_token_count'],official_cot_empty=extracted=='',cot_end_present=False,trajectory_marker_present=False))
assert extract_between_special_tokens(['<|cot_start|>Brake.<|cot_end|><|traj_future_start|>'],'cot')==['Brake.']
assert extract_between_special_tokens(['<|cot_start|>Brake.<|answer_end|><|im_end|>'],'cot')==['']
paths=[Path(inspect.getfile(f)) for f in (helper.create_message,helper.get_processor,load_physical_aiavdataset,extract_between_special_tokens)]
result=dict(status='CPU_CHECKS_PASSED',dataset_revision=run['dataset_revision'],model_revision=run['model_revision_resolved'],cases=results,official_extraction_reproduction=checks,upstream_git_head=subprocess.check_output(['git','-C','/scratch/rvummad/student-a-setup/alpamayo1.5','rev-parse','HEAD'],text=True).strip(),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(paths)},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Two dev clips and one saved native-generation failure; CPU preprocessing/extraction checks only. No model inference or change to the running sampler.')
output.write_text(json.dumps(result,indent=2)+'\n')
print('Fresh data and cached data produce identical inputs on both clips. Official extractor reproduces missing-end failure; valid control passes.')
