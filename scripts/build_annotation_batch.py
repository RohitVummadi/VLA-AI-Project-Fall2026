"""Build a traceable blind human batch from complete, saved dev runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from eval.headroom import read_dev_manifest, read_jsonl
from sampling.benchmark import load_observations
from selection.cors import group_samples


def normalize(text):
    return re.sub(r'\W+', ' ', text.casefold()).strip()


def screen(text):
    for name, pattern in [('nudge', r'\bnudge|\bshift slightly|\bmove over'),
                          ('lane_change', r'\bchange lanes?\b|\blane change\b|\bmerge\b'),
                          ('turn', r'\bturn(?:ing)? (?:left|right)\b|\b(?:left|right) turn\b'),
                          ('stop', r'\bstop\b|\bhalt\b'),
                          ('decelerate', r'\bslow|\bdecelerat|\breduce speed|\bbrake\b')]:
        if re.search(pattern, text.casefold()): return name
    return 'other'


def choose(rows, excluded, seed=42):
    """75 unique texts/model; include five/category/model before filling."""
    rows = sorted(rows, key=lambda r:(r['model'],r['clip_id'],r['sample_id'],r['reasoning_text']))
    random.Random(seed).shuffle(rows)
    models = sorted({r['model'] for r in rows})
    if len(models) != 2: raise ValueError('The batch needs outputs from both models')
    used, selected = set(excluded), []
    for model in models:
        chosen = []
        def take(candidates, count):
            for row in candidates:
                key = normalize(row['reasoning_text'])
                if key and key not in used:
                    used.add(key); chosen.append(row)
                    count -= 1
                    if count == 0: return
            raise ValueError(f'Insufficient unused diverse texts for {model}; obtain more real outputs')
        pool = [r for r in rows if r['model'] == model]
        for category in ('nudge','lane_change','turn','stop','decelerate'):
            take([r for r in pool if screen(r['reasoning_text']) == category],5)
        take(pool,75-len(chosen))
        selected.extend(chosen)
    random.Random(seed).shuffle(selected)
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,nargs='+',required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    manifest=read_dev_manifest('configs/splits/dev.csv')
    dev={r['clip_id'] for r in manifest}
    excluded=set()
    for path in Path('parsing').glob('annotations_review*.csv'):
        with path.open(newline='') as stream:
            for r in csv.DictReader(stream): excluded.add(normalize(r['reasoning_text']))
    rows=[]
    for path in a.inputs:
        saved=read_jsonl(path); groups=group_samples(saved)
        if set(groups)!=dev: raise ValueError('Inputs must contain exactly 300 dev clips')
        run,_=load_observations(path,len(next(iter(groups.values()))))
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        for r in saved:
            rows.append(dict(r,source_sha256=digest,source_file=str(path),
                             run_source_sha256=run['sampling_python_source_sha256']))
    selected=choose(rows,excluded)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    blind=[]; provenance=[]
    for index,row in enumerate(selected,1):
        identity=f'R{index:03d}'
        blind.append(dict(id=identity,reasoning_text=row['reasoning_text']))
        provenance.append(dict(id=identity,screening_stratum=screen(row['reasoning_text']),
                               **{key:row.get(key) for key in ('clip_id','sample_id','model','temperature',
                                  'seed','model_revision_resolved','dataset_revision','source_file',
                                  'source_sha256','run_source_sha256')}))
    for name,fields in [('blind_annotation_150.csv',['id','reasoning_text']),
                         ('annotator1.csv',['id','reasoning_text','long','lat','annotator_name','annotation_date']),
                         ('annotator2.csv',['id','reasoning_text','long','lat','annotator_name','annotation_date'])]:
        with (a.output_dir/name).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(blind)
    (a.output_dir/'source_manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__=='__main__': main()
