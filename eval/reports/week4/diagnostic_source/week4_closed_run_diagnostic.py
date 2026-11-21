"""Audit one closed full-dev attempt, then describe only its valid sample pairs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from scripts.build_annotation_batch import annotation_source
from eval.headroom import read_dev_manifest

path=Path(sys.argv[1]); output=Path(sys.argv[2])
dev={row['clip_id'] for row in read_dev_manifest('configs/splits/dev.csv')}
rows,run=annotation_source(path,dev)
freeze=json.loads(Path('configs/parser_v3_candidate.json').read_text())
assert hashlib.sha256(Path('parsing/intent.py').read_bytes()).hexdigest()==freeze['parser_sha256']
assert run['status'] in ('complete','failed')
assert run['successful_clips']+run['failures']==len(dev)==300
subprocess.run([sys.executable,'-m','sampling.diversity',str(path),'--parser',freeze['parser'],'--output',str(output)],check=True)
result=json.loads(output.read_text())
assert result['clips']==run['successful_clips']
assert result['k']==run['settings']['k']
assert sum(result['statistics']['distinct_parsed_intents']['counts'].values())==result['clips']
result.update(checked_utc=datetime.now(timezone.utc).isoformat(),source_run_status=run['status'],requested_clips=run['requested_clips'],successful_clips=run['successful_clips'],failed_clips=run['failures'],failed_clip_ids=[json.loads(line)['clip_id'] for line in path.with_suffix('.errors.jsonl').read_text().splitlines() if line.strip()],run_record_sha256=hashlib.sha256(path.with_suffix('.run.json').read_bytes()).hexdigest(),diagnostic_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),dataset_revision=run['dataset_revision'],model_revision_resolved=run['model_revision_resolved'],sampling_python_source_sha256=run['sampling_python_source_sha256'],slurm_job_id=run['slurm_job_id'],scope='Conditional descriptive diagnostic on valid complete clip/sample pairs only. Failed clips are excluded and listed, which can bias results. Not a full300-dev performance result or go/no-go decision.')
output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({key:result[key] for key in ('source_run_status','requested_clips','successful_clips','failed_clips','k','statistics')}))
