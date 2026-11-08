"""Preserve final raw attempts after the existing GPU allocation closes."""
from pathlib import Path
import hashlib,json,tarfile
root=Path('/scratch/rvummad/week4-gpu/19752142')
output=Path('/scratch/rvummad/week4-final-closed-attempts.tar.gz')
assert not output.exists()
files=[p for p in sorted(root.iterdir()) if p.is_file()]
files+=sorted((root/'model1').glob('k16_t10.*'))
files+=sorted((root/'model1').glob('sweep.json'))
log=Path('/scratch/rvummad/week4-gpu-19752142.log')
if log.exists():files.append(log)
assert files and any(p.name=='k16_t10.run.json' for p in files)
with tarfile.open(output,'w:gz') as archive:
 for p in files:archive.add(p,arcname=str(p.relative_to(root)) if p.is_relative_to(root) else p.name,recursive=False)
receipt=dict(job_exit_present=(root/'job-exit.txt').exists(),archive_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
