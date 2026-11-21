"""Rebuild a clean human batch with the existing, unchanged batch builder."""
import csv,hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile,zipfile
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from scripts.build_annotation_batch import normalize,screen

repo=Path.cwd().resolve();pub=repo/'submission/week4';out=pub/'annotation/traceable_150_clean'
assert not out.exists(),'Preserve prior batches; choose a new output directory'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
 with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
old_parser=json.loads((repo/'configs/parser_v3_candidate.json').read_text())
main=subprocess.check_output(['git','rev-parse','origin/main'],text=True).strip()
parser_bytes=subprocess.check_output(['git','show',main+':parsing/intent_v3.py'])
schema_bytes=subprocess.check_output(['git','show',main+':parsing/schema_v3_spec.md'])
freeze=dict(status='candidate_snapshot_human_confirmation_pending',prepared_utc=datetime.now(timezone.utc).isoformat(),parser='parsing.intent_v3:parse_intent',parser_sha256=hashlib.sha256(parser_bytes).hexdigest(),guidelines_sha256=digest(repo/'parsing/annotation_guidelines.md'),schema_sha256=hashlib.sha256(schema_bytes).hexdigest(),source_revision=main,development_inputs='User reports approximately20% of the original150 were used for schema development. Exclude the entire original150, every previously published traceable150 text and all historical review-development CSVs.',protocol='Isaac must confirm this implementation and full human guidelines are frozen before annotation. No parser predictions or human labels are generated. Existing experiment parser/configuration remains unchanged.')
exclusion_files=sorted((repo/'parsing').glob('annotations_review*.csv'))+[pub/'annotation/original_blind_annotation_150.csv',pub/'annotation/traceable_150/blind_annotation_150.csv']
excluded={normalize(r['reasoning_text']) for p in exclusion_files for r in rows(p)}
archives={'model15':pub/'evidence/recovery-model15-remaining-closed-attempts.tar.gz','model1':pub/'evidence/recovery-model1-k16-t08-closed-attempt.tar.gz'}
archive_metadata={}
with tempfile.TemporaryDirectory(prefix='week4-clean-batch-') as temporary:
 stage=Path(temporary);(stage/'configs').mkdir();(stage/'parsing').mkdir();inputs=[]
 for p in (repo/'configs').iterdir():
  if p.name!='parser_v3_candidate.json':(stage/'configs'/p.name).symlink_to(p,target_is_directory=p.is_dir())
 (stage/'configs/parser_v3_candidate.json').write_text(json.dumps(freeze,indent=2)+'\n')
 for index,p in enumerate(exclusion_files):(stage/'parsing'/f'annotations_review_exclusion_{index}.csv').symlink_to(p)
 for model,archive in archives.items():
  folder=stage/model;folder.mkdir()
  with tarfile.open(archive) as tar:
   members=[m for m in tar.getmembers() if m.name.startswith('k16_t08.')]
   assert len(members)==5
   for member in members:
    assert member.isfile() and Path(member.name).name==member.name
    (folder/member.name).write_bytes(tar.extractfile(member).read())
  sample=folder/'k16_t08.jsonl'
  archive_metadata[str(sample)]=dict(source_archive=str(archive.relative_to(repo)),source_archive_sha256=digest(archive),source_member='k16_t08.jsonl',source_run_record_sha256=digest(sample.with_suffix('.run.json')))
  inputs.append(sample)
 environment=dict(os.environ,PYTHONPATH=str(repo))
 subprocess.run([sys.executable,'-m','scripts.build_annotation_batch','--inputs',*map(str,inputs),'--output-dir',str(out)],cwd=stage,env=environment,check=True)
 manifest=json.loads((out/'source_manifest.json').read_text())
 input_digests={str(p):digest(p) for p in inputs}
 raw={str(p):{(r['clip_id'],r['sample_id']):r for r in (json.loads(line) for line in p.read_text().splitlines() if line.strip())} for p in inputs}
 blind=rows(out/'blind_annotation_150.csv');texts={r['id']:r['reasoning_text'] for r in blind}
 for row in manifest:
  original=raw[row['source_file']][row['clip_id'],row['sample_id']]
  assert texts[row['id']]==original['reasoning_text'] and input_digests[row['source_file']]==row['source_sha256']
  row.update(archive_metadata[row['source_file']])
 (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
protocol=json.loads((out/'batch_protocol.json').read_text());assert protocol['rows']==150 and len(blind)==150
assert Counter(p['model'] for p in manifest)=={'nvidia/Alpamayo-1.5-10B':75,'nvidia/Alpamayo-R1-10B':75}
assert len({normalize(r['reasoning_text']) for r in blind})==150
assert not ({normalize(r['reasoning_text']) for r in blind}&excluded)
assert all(not short for short in protocol['target_shortages'].values()),'Do not claim all stratum targets if shortages remain'
assert protocol['strata']==dict(Counter(screen(r['reasoning_text']) for r in blind))
shutil.copyfile(repo/'parsing/annotation_guidelines.md',out/'guidelines.md')
(out/'parser_candidate_snapshot.py.txt').write_bytes(parser_bytes);(out/'schema_candidate_snapshot.md').write_bytes(schema_bytes)
with (out/'adjudicated_template.csv').open('x',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=['id','reasoning_text','long','lat','adjudicator_name','adjudication_date','resolution_notes']);writer.writeheader();writer.writerows(blind)
instructions='Confirm the frozen schema/guidelines with Isaac before starting. Label annotation.csv independently. Keep IDs and text unchanged. Fill long,lat,your name and date on every row. Do not view parser suggestions, coordinator provenance or the other completed sheet. Return both independent sheets so fieldwise Cohen kappa can be computed before discussion; adjudicate only afterward. Parser scoring follows adjudication. No human labels or parser suggestions are supplied here.\n'
for index in (1,2):
 sheet=rows(out/f'annotator{index}.csv');assert [{k:r[k] for k in ('id','reasoning_text')} for r in sheet]==blind
 assert all(not r[k] for r in sheet for k in ('long','lat','annotator_name','annotation_date'))
 with zipfile.ZipFile(out/f'annotator{index}_packet.zip','w',zipfile.ZIP_DEFLATED) as z:
  z.write(out/f'annotator{index}.csv','annotation.csv');z.write(out/'guidelines.md','guidelines.md');z.writestr('instructions.txt',instructions)
 with zipfile.ZipFile(out/f'annotator{index}_packet.zip') as z:assert z.testzip() is None and set(z.namelist())=={'annotation.csv','guidelines.md','instructions.txt'}
(out/'README.txt').write_text('Primary replacement batch. All150 texts are new relative to the original supplied150, the previously published traceable150, and historical review-development CSVs. Source attempts are fully accounted300-dev runs with recorded failures, not full-dev performance evidence. Give Isaac annotator1_packet.zip and Rohit annotator2_packet.zip after Isaac confirms the exact parser snapshot and full guidelines freeze. Keep coordinator provenance separate. Preserve both completed independent sheets, compute longitudinal/lateral kappa before discussion, adjudicate into the separate template, then score the confirmed frozen parser. Yield and cause_entities remain outside Week4 field accuracy. Do not run proposed-label generation on these texts before reviews. No existing experiment parser, score or source output is changed.\n')
record=dict(status='CLEAN_BATCH_READY_FREEZE_CONFIRMATION_PENDING',created_utc=datetime.now(timezone.utc).isoformat(),rows=150,normalized_duplicate_texts=0,excluded_unique_texts=len(excluded),normalized_overlap_with_exclusions=0,exclusions=[dict(path=str(p.relative_to(repo)),sha256=digest(p),rows=len(rows(p))) for p in exclusion_files],parser_freeze=freeze,existing_experiment_parser=old_parser,existing_experiment_parser_changed=False,human_annotations_completed=0,intended_reviewers=['Isaac','Rohit'],strata=protocol['strata'],target_shortages=protocol['target_shortages'],builder_sha256=digest(repo/'scripts/build_annotation_batch.py'),preparation_script_sha256=digest(__file__),file_sha256={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()})
(out/'freeze_record.json').write_text(json.dumps(record,indent=2)+'\n')
assert json.loads((repo/'configs/parser_v3_candidate.json').read_text())==old_parser
print(json.dumps({k:record[k] for k in ('status','rows','excluded_unique_texts','normalized_overlap_with_exclusions','strata','target_shortages')}))
