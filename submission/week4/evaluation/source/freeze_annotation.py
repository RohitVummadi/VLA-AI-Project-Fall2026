"""Build the planned batch and two blind human packets with existing tools."""
import csv,hashlib,json,shutil,subprocess,sys,zipfile
from datetime import datetime,timezone
from pathlib import Path
root=Path('/scratch/rvummad/week4-gpu/19752142')
out=Path('/scratch/rvummad/week4-annotation-frozen-19752142')
subprocess.run([sys.executable,'-m','scripts.build_annotation_batch','--inputs',str(root/'model15/k16_t08.jsonl'),str(root/'model1/k16_t08.jsonl'),'--output-dir',str(out)],check=True)
freeze=json.loads(Path('configs/parser_v3_candidate.json').read_text())
assert hashlib.sha256(Path('parsing/intent.py').read_bytes()).hexdigest()==freeze['parser_sha256']
assert hashlib.sha256(Path('parsing/annotation_guidelines.md').read_bytes()).hexdigest()==freeze['guidelines_sha256']
shutil.copyfile('parsing/annotation_guidelines.md',out/'guidelines.md')
protocol=json.loads((out/'batch_protocol.json').read_text())
assert protocol['rows']==150
reference=list(csv.DictReader((out/'blind_annotation_150.csv').open(newline='')))
assert len(reference)==150 and len({r['id'] for r in reference})==150
instructions='Complete annotation.csv independently using guidelines.md. Keep IDs and text unchanged. Fill long,lat,your name and date on every row. Do not view the other annotator sheet, parser predictions, or coordinator source_manifest.json. Return your completed CSV before discussing labels. Disagreements are adjudicated only after both independent sheets are preserved.\n'
(out/'annotator_instructions.txt').write_text(instructions)
for index in (1,2):
 path=out/f'annotator{index}.csv';rows=list(csv.DictReader(path.open(newline='')))
 assert [{k:r[k] for k in ('id','reasoning_text')} for r in rows]==reference
 assert all(not r[k] for r in rows for k in ('long','lat','annotator_name','annotation_date'))
 with zipfile.ZipFile(out/f'annotator{index}_packet.zip','w',zipfile.ZIP_DEFLATED) as z:
  z.write(path,'annotation.csv');z.write(out/'guidelines.md','guidelines.md');z.writestr('instructions.txt',instructions)
 with zipfile.ZipFile(out/f'annotator{index}_packet.zip') as z:
  assert set(z.namelist())=={'annotation.csv','guidelines.md','instructions.txt'} and z.testzip() is None
with (out/'adjudicated_template.csv').open('x',newline='') as stream:
 writer=csv.DictWriter(stream,fieldnames=['id','reasoning_text','long','lat','adjudicator_name','adjudication_date','resolution_notes']);writer.writeheader();writer.writerows(reference)
assert len(list(csv.DictReader((out/'adjudicated_template.csv').open(newline=''))))==150
(out/'README.txt').write_text('Coordinator packet: give Isaac annotator1_packet.zip and Zach annotator2_packet.zip, or record two other distinct human reviewers. They must confirm the guidelines/freeze before labeling and work independently. source_manifest.json and batch_protocol.json are coordinator provenance, not annotation aids. Do not use the original provenance-unverified CSV. Preserve independent sheets before adjudicating. After both sheets are complete, record final labels for all150 rows in adjudicated_template.csv, with the adjudicator name/date and reasons for disagreements. No human labels or scores are supplied by this package.\n')
record=dict(status='TRACEABLE_BATCH_READY_HUMAN_CONFIRMATION_PENDING',frozen_utc=datetime.now(timezone.utc).isoformat(),rows=150,human_labels_supplied=0,team_freeze_confirmation='pending',source_policy=protocol['source_policy'],parser_freeze=freeze,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file()})
(out/'freeze_record.json').write_text(json.dumps(record,indent=2)+'\n')
archive=Path(shutil.make_archive(str(out),'zip',out))
print('batch_archive_sha256',hashlib.sha256(archive.read_bytes()).hexdigest())
print(json.dumps(dict(status=record['status'],strata=protocol['strata'],shortages=protocol['target_shortages'])))
