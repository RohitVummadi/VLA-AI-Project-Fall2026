"""Build a traceable blind human batch from audited dev sample pairs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from eval.headroom import read_dev_manifest, read_jsonl
from sampling.benchmark import load_observations
from sampling.audit import audit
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


def choose(rows, excluded, seed=42, *, per_model=75):
    """Pick unique texts with a target of five per stratum and model."""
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
            candidates=[r for r in pool if screen(r['reasoning_text']) == category]
            count=min(5,len({normalize(r['reasoning_text']) for r in candidates}-used-{''}))
            if count:take(candidates,count)
        take(pool,per_model-len(chosen))
        selected.extend(chosen)
    if not {'nudge','lane_change','turn','stop','decelerate'}.issubset(screen(r['reasoning_text']) for r in selected):
        raise ValueError('Available outputs do not cover every required language stratum')
    random.Random(seed).shuffle(selected)
    return selected


def annotation_source(path,dev):
    """A failed full attempt can supply complete clip pairs, never performance claims."""
    saved=read_jsonl(path);groups=group_samples(saved)
    run=json.loads(path.with_suffix('.run.json').read_text())
    k=len(next(iter(groups.values())))
    pin=Path('configs/dataset_revision.txt').read_text().strip()
    if (run['settings']['k']!=k or run.get('dataset_revision')!=pin
            or not run.get('model_revision_resolved') or any(
                r.get('dataset_revision')!=pin or r.get('model_revision_resolved')!=run['model_revision_resolved'] for r in saved)):
        raise ValueError('Source samples and run revisions must match the current dataset pin')
    if run.get('status')=='complete':
        if set(groups)!=dev:raise ValueError('Complete input does not cover all300 dev clips')
        load_observations(path,k)
    else:
        if (run.get('status')!='failed' or set(run['clip_ids'])!=dev or len(run['clip_ids'])!=300
                or run.get('requested_clips')!=300 or run.get('successful_clips')!=len(groups)
                or run.get('failures',0)+len(groups)!=300 or not set(groups).issubset(dev)):
            raise ValueError('Incomplete source must account for every dev clip')
        errors=read_jsonl(path.with_suffix('.errors.jsonl'));failed=[r['clip_id'] for r in errors]
        if len(failed)!=run['failures'] or len(set(failed))!=len(failed) or set(failed)&set(groups) or set(failed)|set(groups)!=dev:
            raise ValueError('Source error evidence does not account for missing clips')
        audit(path,k,len(groups),list(groups))
        metrics=read_jsonl(path.with_suffix('.metrics.jsonl'))
        if len(metrics)!=len(groups) or {m['clip_id'] for m in metrics}!=set(groups):
            raise ValueError('Source metrics do not match complete clip groups')
        for m in metrics:
            if m['k']!=k or any(r['seed']!=m['seed'] or r['runtime_s']!=m['inference_s'] for r in groups[m['clip_id']]):
                raise ValueError('Source metrics do not match saved sample pairs')
    return saved,run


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
        saved,run=annotation_source(path,dev)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        for r in saved:
            rows.append(dict(r,source_sha256=digest,source_file=str(path),
                             run_source_sha256=run['sampling_python_source_sha256'],
                             source_run_status=run['status'],source_successful_clips=run['successful_clips'],
                             source_failed_clips=run['failures']))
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
        provenance[-1].update({key:row[key] for key in ('source_run_status','source_successful_clips','source_failed_clips')})
    for name,fields in [('blind_annotation_150.csv',['id','reasoning_text']),
                         ('annotator1.csv',['id','reasoning_text','long','lat','annotator_name','annotation_date']),
                         ('annotator2.csv',['id','reasoning_text','long','lat','annotator_name','annotation_date'])]:
        with (a.output_dir/name).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(blind)
    (a.output_dir/'source_manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
    from collections import Counter
    by_model={model:dict(Counter(r['screening_stratum'] for r in provenance if r['model']==model))
              for model in sorted({r['model'] for r in provenance})}
    (a.output_dir/'batch_protocol.json').write_text(json.dumps(dict(rows=150,
        strata=dict(Counter(r['screening_stratum'] for r in provenance)),
        strata_by_model=by_model,target_per_model_per_stratum=5,
        target_shortages={model:{category:5-counts.get(category,0) for category in ('nudge','lane_change','turn','stop','decelerate')
                                if counts.get(category,0)<5} for model,counts in by_model.items()},
        source_policy='Complete sample pairs from fully accounted300-dev attempts, including explicitly failed runs. This batch does not establish full-dev model performance.',
        parser_freeze=json.loads(Path('configs/parser_v3_candidate.json').read_text())),indent=2)+'\n')


if __name__=='__main__': main()
