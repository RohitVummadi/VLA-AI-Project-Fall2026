"""Prepare separate Week 5 development texts and a blind review packet."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

from eval.headroom import read_dev_manifest
from scripts.build_annotation_batch import annotation_source, choose, normalize, screen


def write_sheet(file, rows, columns=()):
    with file.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'reasoning_text', *columns])
        writer.writeheader()
        writer.writerows(rows)


def prior_texts(paths):
    excluded = set()
    for path in paths:
        with path.open(newline='', encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            if 'reasoning_text' in (reader.fieldnames or ()):
                excluded.update(normalize(row['reasoning_text']) for row in reader if row['reasoning_text'])
    return excluded


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--inputs', type=Path, nargs='+', required=True)
    cli.add_argument('--exclude', type=Path, nargs='*', default=[])
    cli.add_argument('--output-dir', type=Path, required=True)
    args = cli.parse_args()
    dev = {row['clip_id'] for row in read_dev_manifest(Path('configs/splits/dev.csv'))}
    exclusions = sorted(Path('parsing').glob('*.csv')) + sorted(
        Path('submission/week4/annotation').rglob('*.csv')) + args.exclude
    excluded = prior_texts(exclusions)
    rows, digests = [], {}
    for path in args.inputs:
        source, _ = annotation_source(path, dev)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        digests[str(path)] = digest
        rows.extend(dict(row, source_sha256=digest) for row in source)
    development = choose(rows, excluded, per_model=50)
    development_keys = {normalize(row['reasoning_text']) for row in development}
    heldout = choose(rows, excluded | development_keys, seed=43, per_model=50)
    heldout_keys = {normalize(row['reasoning_text']) for row in heldout}
    if len(development_keys) != 100 or len(heldout_keys) != 100 or heldout_keys & (development_keys | excluded):
        raise ValueError('Week 5 packets require 100 distinct, disjoint texts each')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    provenance = {}
    for name, prefix, selected in (('development', 'D', development), ('heldout', 'H', heldout)):
        blind = []
        source_rows = []
        for index, row in enumerate(selected, 1):
            identity = f'{prefix}{index:03d}'
            blind.append(dict(id=identity, reasoning_text=row['reasoning_text']))
            source_rows.append(dict(id=identity, stratum=screen(row['reasoning_text']),
                                    **{field: row[field] for field in ('source_sha256', 'clip_id', 'sample_id', 'model')}))
        write_sheet(args.output_dir / f'{name}.csv', blind)
        provenance[name] = source_rows
        if name == 'heldout':
            for index in (1, 2):
                write_sheet(args.output_dir / f'annotator_{index}.csv', blind,
                            ('long', 'lat', 'annotator_name', 'annotation_date'))
            write_sheet(args.output_dir / 'adjudicated.csv', blind,
                        ('long', 'lat', 'adjudicator_name', 'adjudication_date'))
    shutil.copyfile('parsing/annotation_guidelines.md', args.output_dir / 'guidelines.md')
    protocol = dict(status='WAITING_FOR_PARSER_FREEZE_AND_OVERLAP_CONFIRMATION',
                    known_prior_distinct_texts=len(excluded), known_overlap=0, source_sha256=digests,
                    exclusions={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in exclusions},
                    strata={name: dict(Counter(row['stratum'] for row in records))
                            for name, records in provenance.items()},
                    source_rows=provenance)
    (args.output_dir / 'coordinator_provenance.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(f'Prepared 100 development and 100 blind texts with zero overlap with {len(excluded)} recorded prior texts')


if __name__ == '__main__':
    main()
