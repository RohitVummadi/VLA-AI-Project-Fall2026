"""Copy the official example with only the documented SDPA loading change."""
from pathlib import Path
import hashlib
import json
import sys

def prepare(repo, output):
    source = Path(repo)/'src/alpamayo1_5/test_inference.py'
    original = source.read_text()
    old = 'Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16)'
    if original.count(old) != 1:
        raise ValueError('Official load call changed; inspect source before patching')
    updated = original.replace(old, old[:-1]+', attn_implementation="sdpa")')
    target = Path(output)/'test_inference_sdpa.py'
    with target.open('x') as f:
        f.write(updated)
    target.with_suffix('.provenance.json').write_text(json.dumps(dict(
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256(updated.encode()).hexdigest(),
        modification='Only from_pretrained attn_implementation=sdpa'), indent=2)+'\n')
    return target

if __name__ == '__main__':
    prepare(sys.argv[1], sys.argv[2])
