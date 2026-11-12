"""Measure reasoning/intent counts and pairwise planar ADE in saved outputs."""

import argparse
from collections import Counter
import hashlib
import importlib
import inspect
import json
from pathlib import Path

import numpy as np

from selection.cors import configuration, group_samples, pairwise_ade, read_samples


def summarize(rows, parser=None):
    groups = group_samples(rows)
    per_clip = []
    for clip, samples in sorted(groups.items()):
        distances = pairwise_ade(samples)
        pairs = distances[np.triu_indices(len(samples), 1)]
        record = {'clip_id': clip, 'k': len(samples),
                  'distinct_reasoning_strings': len({row['reasoning_text'] for row in samples}),
                  'mean_pairwise_ade_m': float(pairs.mean()) if len(pairs) else 0.0}
        if parser:
            intents = [parser(row['reasoning_text']) for row in samples]
            record['distinct_parsed_intents'] = len({(x['long'], x['lat']) for x in intents})
        per_clip.append(record)
    statistics = {}
    for field in ['distinct_reasoning_strings', 'mean_pairwise_ade_m'] + (
            ['distinct_parsed_intents'] if parser else []):
        values = [row[field] for row in per_clip]
        statistics[field] = {'mean': float(np.mean(values)), 'median': float(np.median(values)),
                             'distribution': sorted(values)}
        if field.startswith('distinct_'):
            statistics[field]['counts'] = dict(sorted(Counter(values).items()))
    first = next(iter(groups.values()))[0]
    return {'clips': len(groups), 'k': len(next(iter(groups.values()))),
            'configuration': configuration(first), 'statistics': statistics,
            'per_clip': per_clip,
            'scope': 'Saved input clips only; no claim of full dev coverage or accuracy.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--parser', help='Explicit frozen module:function; omit for text/trajectory only')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    parser = None
    if a.parser:
        module, separator, function = a.parser.partition(':')
        if not separator:
            p.error('--parser must be module:function')
        parser = getattr(importlib.import_module(module), function)
    groups = read_samples(a.input)
    result = summarize([row for rows in groups.values() for row in rows], parser)
    if parser:
        result['fraction_clips_with_two_or_more_parsed_intents'] = float(np.mean([
            r['distinct_parsed_intents'] >= 2 for r in result['per_clip']]))
    result['parser'] = a.parser
    result['parser_source_sha256'] = (
        hashlib.sha256(Path(inspect.getfile(parser)).read_bytes()).hexdigest()
        if parser else None)
    result['input_sha256'] = hashlib.sha256(a.input.read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
