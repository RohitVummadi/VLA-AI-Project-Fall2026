"""Replay only failed Alpamayo 1.5 dev clips and preserve all saved valid rows."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from eval.headroom import read_dev_manifest, read_jsonl
from selection.cors import configuration, group_samples


ARCHIVES = {
    'k1_t06': 'recovery-k1-failed-attempt',
    'k16_t06': 'recovery-k16-t06-closed-attempt',
    'k16_t08': 'recovery-model15-remaining-closed-attempts',
}


def missing_clips(original, run, errors, dev):
    groups = group_samples(original)
    k = run['settings']['k']
    missing = dev - groups.keys()
    if (run['status'] != 'failed' or set(run['clip_ids']) != dev or len(run['clip_ids']) != len(dev)
            or not groups.keys() <= dev or any(len(rows) != k for rows in groups.values())
            or len(errors) != len(missing) or {row['clip_id'] for row in errors} != missing
            or run['successful_clips'] != len(groups) or run['failures'] != len(missing)):
        raise ValueError('Saved valid and failed clips do not account for the dev manifest')
    return sorted(missing)


def merge(original, repaired, metrics, missing, k):
    grouped = group_samples(original + repaired, requested_k=k)
    if set(missing) & {row['clip_id'] for row in original}:
        raise ValueError('Repair would replace an archived successful clip')
    if {row['clip_id'] for row in repaired} - set(missing):
        raise ValueError('Repair returned a clip outside the retry manifest')
    if len(metrics) != len(missing) or {row['clip_id'] for row in metrics} != set(missing):
        raise ValueError('Repair must account for every failed clip')
    for row in metrics:
        valid = grouped.get(row['clip_id'], ())
        if row['k'] != k or row['k_eff'] != len(valid) or not 0 <= row['raw_malformed'] <= k:
            raise ValueError('Repair coverage differs from its metrics')
        if any(sample['seed'] != row['seed'] or sample['runtime_s'] != row['inference_s'] for sample in valid):
            raise ValueError('Repair metrics disagree with sample seeds or runtimes')
    distribution = Counter(len(rows) for rows in grouped.values())
    distribution[0] = sum(row['k_eff'] == 0 for row in metrics)
    min_valid = 1 if k == 1 else 8
    return original + repaired, dict(
        requested_clips=len(original) // k + len(missing),
        raw_slots=len(original) + len(missing) * k,
        raw_malformed_slots=sum(row['raw_malformed'] for row in metrics),
        effective_k_distribution=dict(sorted(distribution.items())),
        eligible_clips=sum(count for effective_k, count in distribution.items() if effective_k >= min_valid))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output-dir', required=True, type=Path)
    cli.add_argument('--decoded-cache-dir', type=Path)
    cli.add_argument('--prepare-only', action='store_true')
    args = cli.parse_args()
    dest = args.output_dir.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    evidence = Path('submission/week4/evidence')
    dev = {row['clip_id'] for row in read_dev_manifest(Path('configs/splits/dev.csv'))}
    for stem, archive in ARCHIVES.items():
        folder = dest / stem
        folder.mkdir()
        with tarfile.open(evidence / f'{archive}.tar.gz') as source:
            for suffix in ('.jsonl', '.run.json', '.errors.jsonl'):
                filename = stem + suffix
                member, = (item for item in source if Path(item.name).name == filename and item.isfile())
                with source.extractfile(member) as incoming, (folder / filename).open('xb') as saved:
                    shutil.copyfileobj(incoming, saved)
        original = read_jsonl(folder / f'{stem}.jsonl')
        run = json.loads((folder / f'{stem}.run.json').read_text())
        errors = read_jsonl(folder / f'{stem}.errors.jsonl')
        missing = missing_clips(original, run, errors, dev)
        clip_file = folder / 'retry_clips.txt'
        clip_file.write_text('\n'.join(missing) + '\n')
        print(f'{stem}: {len(missing)} failed clips to replay', flush=True)
        if args.prepare_only:
            continue
        settings = run['settings']
        k = settings['k']
        repair = folder / 'repair.jsonl'
        command = [sys.executable, '-m', 'sampling.sample', '--model', '1.5', '--week5-redraw',
                   '--clip-ids-file', str(clip_file), '--output', str(repair), '--warmup', str(settings['warmup'])]
        for name in ('model_revision', 'dataset_revision', 'k', 'temperature', 'top_p', 'seed', 't0_us',
                     'max_generation_length', 'attention'):
            command.extend(('--' + name.replace('_', '-'), str(settings[name])))
        if args.decoded_cache_dir:
            command.extend(('--decoded-cache-dir', str(args.decoded_cache_dir)))
        subprocess.run(command, check=True)
        repaired = read_jsonl(repair)
        if repaired and any(configuration(row) != configuration(original[0]) for row in repaired):
            raise ValueError('Replay configuration or installed model environment differs from the archived run')
        metrics = read_jsonl(repair.with_suffix('.metrics.jsonl'))
        combined, report = merge(original, repaired, metrics, missing, k)
        report['raw_malformed_rate'] = report['raw_malformed_slots'] / report['raw_slots']
        with (dest / f'{stem}.jsonl').open('x') as stream:
            for row in combined:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        (dest / f'{stem}.coverage.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
