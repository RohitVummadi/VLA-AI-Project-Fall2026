"""Copy the official R1 example with only its config-based SDPA fallback."""
import hashlib
import json
from pathlib import Path
import sys

repo, output = map(Path, sys.argv[1:])
source = repo / 'src/alpamayo_r1/test_inference.py'
original = source.read_text()
old = 'model = AlpamayoR1.from_pretrained("nvidia/Alpamayo-R1-10B", dtype=torch.bfloat16).to("cuda")'
new = '''config = AlpamayoR1.config_class.from_pretrained("nvidia/Alpamayo-R1-10B")
config.attn_implementation = "sdpa"
model = AlpamayoR1.from_pretrained("nvidia/Alpamayo-R1-10B", config=config, dtype=torch.bfloat16).to("cuda")'''
if original.count(old) != 1:
    raise SystemExit('Official R1 loading call differs; refusing automatic patch')
updated = original.replace(old, new, 1)
compile(updated, str(source), 'exec')
target = output / 'test_inference_r1_sdpa.py'
with target.open('x') as handle:
    handle.write(updated)
with target.with_suffix('.provenance.json').open('x') as handle:
    json.dump(dict(source=str(source), source_sha256=hashlib.sha256(original.encode()).hexdigest(),
                   output_sha256=hashlib.sha256(updated.encode()).hexdigest(),
                   modification='Set public config.attn_implementation=sdpa before loading; no official file edited'), handle, indent=2)
