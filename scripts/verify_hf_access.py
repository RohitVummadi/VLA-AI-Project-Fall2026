"""Authenticated access checks and bounded small-file downloads; never load weights."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

REPOS = [('nvidia/Cosmos-Reason2-8B', 'model', 'config.json'),
         ('nvidia/Alpamayo-1.5-10B', 'model', 'config.json'),
         ('nvidia/Alpamayo-R1-10B', 'model', 'config.json'),
         ('nvidia/PhysicalAI-Autonomous-Vehicles', 'dataset', 'README.md')]
MAX_BYTES = 2 * 1024 * 1024


def check_access(api, download, file_metadata, file_url):
    api.whoami()  # Validate login; do not print the returned account/token details.
    results = []
    for repo, kind, filename in REPOS:
        item = dict(repo_id=repo, repo_type=kind, filename=filename)
        try:
            api.auth_check(repo_id=repo, repo_type=kind)
            info = file_metadata(file_url(repo, filename=filename, repo_type=kind), token=True)
            if not info.commit_hash or info.size is None or not 0 <= info.size <= MAX_BYTES:
                raise ValueError('Metadata file missing, unknown size, or exceeds 2 MiB limit')
            path = Path(download(repo_id=repo, repo_type=kind, filename=filename,
                                 revision=info.commit_hash, token=True))
            if path.stat().st_size > MAX_BYTES:
                raise ValueError('Downloaded metadata exceeded size limit')
            item.update(status='accepted', revision=info.commit_hash, bytes=path.stat().st_size, local_path=str(path))
        except Exception as exc:
            # No exception text: remote auth errors can contain sensitive request context.
            item.update(status='failed', error_type=type(exc).__name__)
        results.append(item)
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get('HF_HOME'):
        p.error('Set HF_HOME to /scratch/$USER/huggingface before running')
    from huggingface_hub import HfApi, hf_hub_download, get_hf_file_metadata, hf_hub_url
    try:
        results = check_access(HfApi(token=True), hf_hub_download, get_hf_file_metadata, hf_hub_url)
    except Exception as exc:
        print(f'Login check failed ({type(exc).__name__}). Run hf auth login privately in terminal.', file=sys.stderr)
        return 3
    record = dict(checked_utc=datetime.now(timezone.utc).isoformat(), repositories=results,
                  max_file_bytes=MAX_BYTES, weights_downloaded=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(record, indent=2)+'\n')
    for item in results:
        print(f"{item['repo_id']}: {item['status']}" +
              (f" ({item['error_type']})" if 'error_type' in item else ' — authenticated access and small file verified'))
    return 0 if all(r['status'] == 'accepted' for r in results) else 1

if __name__ == '__main__':
    sys.exit(main())
