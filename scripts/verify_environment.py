"""Verify an installed official environment without loading weights or dataset files."""
import argparse
from datetime import datetime, timezone
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


def dependency_issues(distribution):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    problems, skipped = [], []
    for raw in metadata.requires(distribution) or []:
        requirement = Requirement(raw)
        if requirement.marker and not requirement.marker.evaluate({'extra': ''}):
            continue
        name = canonicalize_name(requirement.name)
        if name == 'flash-attn':
            skipped.append(raw)
            continue
        try:
            installed = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            problems.append(f'Missing: {requirement.name}')
            continue
        if requirement.specifier and installed not in requirement.specifier:
            problems.append(f'{requirement.name}: {installed} does not satisfy {requirement.specifier}')
    return problems, skipped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['alpamayo1.5', 'alpamayo'], required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    package = 'alpamayo1_5' if a.model == 'alpamayo1.5' else 'alpamayo_r1'
    problems = []
    if sys.version_info[:2] != (3, 12):
        problems.append('Python 3.12 is required')
    versions = {}
    for name in [package, 'torch', 'torchvision', 'transformers', 'physical-ai-av', 'huggingface-hub']:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
            problems.append(f'Missing distribution: {name}')
    skipped = []
    if versions[package]:
        issues, skipped = dependency_issues(package)
        problems.extend(issues)
    for module in [f'{package}.helper', f'{package}.load_physical_aiavdataset', f'{package}.models.{package}',
                   'torchvision', 'physical_ai_av']:
        try:
            importlib.import_module(module)
        except Exception as exc:
            problems.append(f'Import failed: {module} ({type(exc).__name__})')
    # Read only the source revision; do not fetch, change branches, commit or push.
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], text=True, capture_output=True).stdout.strip() or None
    record = dict(checked_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                  versions=versions, upstream_commit=revision, attention='sdpa',
                  intentional_uninstalled_dependencies=skipped,
                  problems=problems, status='verified' if not problems else 'failed',
                  model_loaded=False, dataset_loaded=False, gpu_inference_run=False)
    a.output.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))
    return 1 if problems else 0

if __name__ == '__main__':
    sys.exit(main())
