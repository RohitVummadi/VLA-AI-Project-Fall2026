"""Reproduce the offline Student D NPZ from the published verified export.

Uses Adeniyi PR12's array layout without rerunning a loader or changing labels.
Choose a fresh output filename; existing artifacts are never overwritten.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();output=args.output;provenance=output.with_suffix('.provenance.json')
    if output.suffix!='.npz':p.error('Output must end with.npz')
    if output.exists() or provenance.exists():raise FileExistsError('Choose a fresh output filename')
    expected={}
    for split in ('dev','test'):
        with (ROOT/f'configs/splits/{split}.csv').open() as stream:
            for r in csv.DictReader(stream):expected[r['clip_id']]=int(r['t0_us'])
    pin=(ROOT/'configs/dataset_revision.txt').read_text().strip()
    archive=ROOT/'submission/week4/evidence/original-ground-truth.tar.gz'
    rows=[];digest=hashlib.sha256()
    with tarfile.open(archive) as saved:
        for line in saved.extractfile('week4-ground-truth/ground_truth.jsonl'):
            digest.update(line);r=json.loads(line)
            assert r['dataset_revision']==pin and r['frame']=='ego_at_t0' and r['time_step_s']==.1
            assert expected[r['clip_id']]==r['t0_us']
            rows.append((r['clip_id'],r['t0_us'],r['trajectory'],r['current_speed']))
    assert len(rows)==len({r[0] for r in rows})==len(expected)==1300
    assert {r[0] for r in rows}==set(expected)
    xyz=np.asarray([r[2] for r in rows]);speeds=np.asarray([r[3] for r in rows])
    assert xyz.shape==(1300,64,3) and np.isfinite(xyz).all()
    assert np.isfinite(speeds).all() and np.all(speeds>=0)
    summary=json.loads((ROOT/'eval/reports/week4/real_ground_truth_summary.json').read_text())
    assert digest.hexdigest()==summary['alignment']['input_sha256']
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as stream:
        np.savez_compressed(stream,clip_ids=np.array([r[0] for r in rows]),
                            t0_us=np.array([r[1] for r in rows]),trajectories=xyz[:,:,:2],speeds=speeds)
    with provenance.open('x') as stream:
        json.dump(dict(clips=1300,frame='ego_at_t0',time_step_s=.1,dataset_revision=pin,
            source_jsonl_sha256=digest.hexdigest(),npz_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            script='scripts/export_gt_npz.py',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            credit='Offline NPZ handoff layout from Adeniyi PR12; populated from verified export without alternative thresholds or duplicate inference.'),stream,indent=2)
    print('Verified1300 futures and wrote offline NPZ')


if __name__=='__main__':main()
