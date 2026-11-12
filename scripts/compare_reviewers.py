"""Calculate nominal inter-annotator agreement before reconciliation or parser scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.score_annotations import completed_sheet, cohen_kappa, digest, read_rows


def compare_reviewers(batch, annotator_a, annotator_b):
    original = read_rows(batch, ['id', 'reasoning_text'])
    a, b = [completed_sheet(path, original) for path in (annotator_a, annotator_b)]
    names = [next(iter(rows.values()))['annotator_name'].strip() for rows in (a, b)]
    if names[0].casefold() == names[1].casefold():
        raise ValueError('Two different annotator names are required')
    ids = list(original)
    result = dict(rows=len(ids), annotators=names,
                  input_sha256={name: digest(path) for name, path in
                                [('batch', batch), ('annotator_a', annotator_a), ('annotator_b', annotator_b)]},
                  method='Unweighted nominal Cohen kappa; UNSPECIFIED and UNKNOWN included',
                  inter_annotator={}, disagreements=[], adjudication_performed=False)
    for field in ('long', 'lat'):
        first, second = [a[i][field] for i in ids], [b[i][field] for i in ids]
        stats = cohen_kappa(first, second)
        differences = [i for i in ids if a[i][field] != b[i][field]]
        stats.update(agreed=len(ids)-len(differences), total=len(ids), disagreement_ids=differences,
                     annotator_a_counts=dict(Counter(first)), annotator_b_counts=dict(Counter(second)))
        result['inter_annotator'][field] = stats
        result['disagreements'].extend(dict(id=i, reasoning_text=original[i]['reasoning_text'], field=field,
                                            annotator_a_label=a[i][field], annotator_b_label=b[i][field])
                                       for i in differences)
    result['disagreeing_texts'] = len({r['id'] for r in result['disagreements']})
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--annotator-a', type=Path, required=True)
    p.add_argument('--annotator-b', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = compare_reviewers(args.batch, args.annotator_a, args.annotator_b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
