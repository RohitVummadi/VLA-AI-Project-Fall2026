"""Score a frozen parser only after two independent human sheets are complete.

All CSVs use id,reasoning_text. Each independent sheet also requires
long,lat,annotator_name,annotation_date. The adjudicated CSV requires
long,lat,adjudicator_name,adjudication_date. Dates are YYYY-MM-DD.
Predicted/proposed label columns are not accepted as human annotations.
Run from the repository root: python -m scripts.score_annotations --help.
"""

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import re


LONG = ('STOP', 'DECELERATE', 'MAINTAIN', 'ACCELERATE', 'UNSPECIFIED', 'UNKNOWN')
LAT = ('KEEP', 'NUDGE_LEFT', 'NUDGE_RIGHT', 'LANE_CHANGE_LEFT', 'LANE_CHANGE_RIGHT',
       'TURN_LEFT', 'TURN_RIGHT', 'UNSPECIFIED', 'UNKNOWN')
SCHEMA = {'long': LONG, 'lat': LAT}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path, required, *, size=150):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set(required).issubset(fields):
            raise ValueError(f'{path}: missing or duplicate CSV columns')
        if any(re.match(r'(?:proposed|predicted|suggested)_(?:long|lat)$', field)
               for field in fields):
            raise ValueError(f'{path}: model suggestions are not independent human annotations')
        rows = list(reader)
    result = {}
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'{path}: malformed CSV row')
        identity = row['id']
        if not identity.strip() or identity != identity.strip() or not row['reasoning_text'].strip():
            raise ValueError(f'{path}: blank or invalid ID/text')
        if identity in result:
            raise ValueError(f'{path}: duplicate ID {identity}')
        result[identity] = row
    if len(result) != size:
        raise ValueError(f'{path}: expected exactly {size} distinct IDs, got {len(result)}')
    return result


def labels(row, source):
    for field, values in SCHEMA.items():
        if row.get(field) not in values:
            raise ValueError(f'{source}: {row.get("id", "prediction")}: invalid or blank {field}')


def completed_sheet(path, original, adjudicated=False):
    name_field, date_field = (('adjudicator_name', 'adjudication_date') if adjudicated
                             else ('annotator_name', 'annotation_date'))
    rows = read_rows(path, ['id', 'reasoning_text', 'long', 'lat', name_field, date_field], size=len(original))
    if rows.keys() != original.keys():
        raise ValueError(f'{path}: IDs differ from original batch')
    for identity, row in rows.items():
        if row['reasoning_text'] != original[identity]['reasoning_text']:
            raise ValueError(f'{path}: text differs from original for {identity}')
        labels(row, path)
        if not row[name_field].strip():
            raise ValueError(f'{path}: {identity}: missing {name_field}')
        try:
            if date.fromisoformat(row[date_field]).isoformat() != row[date_field]:
                raise ValueError('not YYYY-MM-DD')
        except ValueError as error:
            raise ValueError(f'{path}: {identity}: invalid {date_field}; use YYYY-MM-DD') from error
    names = {row[name_field].strip().casefold() for row in rows.values()}
    if not adjudicated and len(names) != 1:
        raise ValueError(f'{path}: each independent sheet must identify one annotator')
    return rows


def cohen_kappa(first, second):
    if not first or len(first) != len(second):
        raise ValueError('Kappa requires matching nonempty label lists')
    n = len(first)
    a, b = Counter(first), Counter(second)
    observed = sum(x == y for x, y in zip(first, second)) / n
    expected = sum(a[value] * b[value] for value in a.keys() | b.keys()) / n**2
    return {'observed_agreement': observed, 'chance_agreement': expected,
            'kappa': (observed - expected) / (1 - expected) if expected < 1 else None,
            'note': 'Kappa is undefined when both annotators use only the same single class.'
                    if expected == 1 else None}


def score_annotations(batch, annotator_a, annotator_b, adjudicated, parser_spec, parser_sha256, *, size=150):
    if not re.fullmatch(r'[0-9a-fA-F]{64}', parser_sha256):
        raise ValueError('Expected parser SHA256 must be 64 hexadecimal characters')
    inputs = [('batch', batch), ('annotator_a', annotator_a),
              ('annotator_b', annotator_b), ('adjudicated', adjudicated)]
    input_hashes = {name: digest(path) for name, path in inputs}
    original = read_rows(batch, ['id', 'reasoning_text'], size=size)
    a = completed_sheet(annotator_a, original)
    b = completed_sheet(annotator_b, original)
    final = completed_sheet(adjudicated, original, adjudicated=True)
    names = [next(iter(rows.values()))['annotator_name'].strip() for rows in (a, b)]
    if names[0].casefold() == names[1].casefold():
        raise ValueError('Two different human annotator names are required')

    module, separator, function = parser_spec.partition(':')
    if not separator or not module or not function or ':' in function:
        raise ValueError('Parser must be module:function')
    parser = getattr(importlib.import_module(module), function)
    if not callable(parser):
        raise ValueError('Selected parser must be callable')
    parser_file = Path(inspect.getsourcefile(parser) or inspect.getfile(parser)).resolve()
    parser_hash = digest(parser_file)
    if parser_hash != parser_sha256.lower():
        raise ValueError('Parser SHA256 mismatch; refusing to score changed source')
    predictions = {}
    for identity, row in original.items():
        prediction = parser(row['reasoning_text'])
        if not isinstance(prediction, dict):
            raise ValueError(f'{identity}: parser must return a long/lat mapping')
        labels(prediction, f'parser {identity}')
        predictions[identity] = prediction
    if digest(parser_file) != parser_hash:
        raise ValueError('Parser source changed during scoring')
    if any(digest(path) != input_hashes[name] for name, path in inputs):
        raise ValueError('Annotation inputs changed during scoring')

    result = {
        'rows': len(original), 'annotators': names,
        'input_sha256': input_hashes,
        'parser': parser_spec, 'parser_file': str(parser_file), 'parser_sha256': parser_hash,
        'parser_sha256_expected': parser_sha256.lower(),
        'inter_annotator': {}, 'parser_accuracy': {},
        'protocol_limitations': [
            'Supplied names/dates do not prove independent human work or that the parser was frozen before scoring.',
            'The parser hash covers its defining source file, not imported helpers or the dependency environment.',
            'Source provenance and untouched-batch eligibility must be established separately.',
            'Do not tune parser rules on this scored batch; use a new untouched batch for a revised parser.',
        ],
    }
    ids = list(original)
    for field, values in SCHEMA.items():
        result['inter_annotator'][field] = cohen_kappa(
            [a[identity][field] for identity in ids], [b[identity][field] for identity in ids])
        confusion = {truth: {prediction: 0 for prediction in values} for truth in values}
        errors = Counter()
        disagreement_ids = []
        for identity in ids:
            truth, prediction = final[identity][field], predictions[identity][field]
            confusion[truth][prediction] += 1
            if a[identity][field] != b[identity][field]:
                disagreement_ids.append(identity)
            if truth != prediction:
                errors[truth, prediction] += 1
        result['inter_annotator'][field]['disagreement_ids'] = disagreement_ids
        correct = sum(confusion[value][value] for value in values)
        result['parser_accuracy'][field] = {
            'correct': correct, 'total': len(ids), 'accuracy': correct / len(ids),
            'confusion_matrix': confusion,
            'common_error_pairs': [{'human': human, 'parser': predicted, 'count': count}
                                   for (human, predicted), count in
                                   sorted(errors.items(), key=lambda item: (-item[1], item[0]))[:10]],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True, help='Original blind text batch CSV')
    parser.add_argument('--size', type=int, choices=(100, 150), default=150)
    parser.add_argument('--annotator-a', type=Path, required=True)
    parser.add_argument('--annotator-b', type=Path, required=True)
    parser.add_argument('--adjudicated', type=Path, required=True)
    parser.add_argument('--parser', required=True, help='Explicit frozen parser module:function')
    parser.add_argument('--parser-sha256', required=True, help='Pre-scoring freeze hash of parser source file')
    parser.add_argument('--output', type=Path, required=True, help='New JSON path; existing files are preserved')
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError('Output already exists; choose a new output path')
        result = score_annotations(args.batch, args.annotator_a, args.annotator_b,
                                   args.adjudicated, args.parser, args.parser_sha256, size=args.size)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    except (ValueError, OSError, ImportError, AttributeError, TypeError) as error:
        parser.exit(2, f'Annotation scoring failed: {error}\n')


if __name__ == '__main__':
    main()
