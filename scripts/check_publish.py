"""Reject accidental weights, credentials, oversized files and symlinks before Git staging."""
from pathlib import Path
import io,re,sys,zipfile
PATTERNS=[rb'hf_[A-Za-z0-9]{20,}',rb'gh[pousr]_[A-Za-z0-9]{20,}',rb'github_pat_[A-Za-z0-9_]{20,}',rb'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----']
def scan(data,name):
    if any(re.search(p,data) for p in PATTERNS):
        raise ValueError('Possible credential in '+name)
    if name.endswith('.zip'):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for member in z.infolist():
                if member.file_size>90*1024**2:
                    raise ValueError('Oversized nested archive member')
                scan(z.read(member),member.filename)
def check(root):
    for p in root.rglob('*'):
        if p.is_symlink(): raise ValueError('Symlink in publish tree')
        if not p.is_file(): continue
        if p.stat().st_size>90*1024**2: raise ValueError('File exceeds 90 MiB: '+p.name)
        if p.suffix in ['.safetensors','.ckpt','.pt','.pth','.bin','.pem','.key'] or p.name.startswith('.env'):
            raise ValueError('Private or model-weight file in publish tree: '+p.name)
        scan(p.read_bytes(),p.name)
if __name__=='__main__': check(Path(sys.argv[1]))
