"""Verify and archive the completed CPU review package without publishing it."""
import csv
import gzip
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from eval.collision import overlaps_many
from eval.obstacles import quaternion_matrices
from scripts.check_gt_collisions import inspect
from scripts.build_cpu_review_package import OUT, ROOT, SOURCE, digest, save_json


def main():
    raw = gzip.decompress((OUT/'aligned_dev_ground_truth.jsonl.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest() == digest(SOURCE/'ground_truth.jsonl')
    rows = [json.loads(line) for line in raw.splitlines()]
    original = [json.loads(line) for line in (ROOT/'data/week4/dev_gt.jsonl').open()]
    manifest = {r['clip_id'] for r in csv.DictReader((ROOT/'configs/splits/dev.csv').open())}
    assert len(rows) == len(original) == len(manifest) == 300
    assert {r['clip_id'] for r in rows} == manifest
    for a,b in zip(rows, original):
        assert {k:v for k,v in a.items() if not k.startswith('obstacle_')} == {k:v for k,v in b.items() if not k.startswith('obstacle_')}
    sanity = json.loads((OUT/'sanity_report.json').read_text())
    recomputed = inspect(rows)
    for key in ('clips','coverage','covered_clips','gt_collision_clips','cases'):
        assert recomputed[key] == sanity[key], key
    extractor = json.loads((OUT/'extractor_manifest.json').read_text())
    prepared = (ROOT/'configs/week4_20_clips.txt').read_text().split()
    assert [r['clip_id'] for r in extractor] == prepared
    assert len(list((OUT/'extractor_plots').glob('*.png'))) == 20
    overlap = json.loads((OUT/'overlap_categories.json').read_text())
    assert {r['clip_id'] for r in overlap} == {r['clip_id'] for r in sanity['cases']}
    assert len(overlap) == len(list((OUT/'overlaps').glob('*.png'))) == 5
    for item in extractor:
        assert 0 <= item['target_timestamp_us']-item['camera_timestamp_us'] <= 100_000
    for item in overlap:
        assert all(0 <= t-a <= 100_000 for t,a in zip(item['camera_target_timestamps_us'], item['camera_actual_timestamps_us']))
        path=OUT/'evidence'/(item['clip_id']+'.raw_obstacles.parquet')
        assert digest(path)==item['raw_parquet_sha256']
        table=pd.read_parquet(path)
        df=table[(table.timestamp_us>=5_200_000)&(table.timestamp_us<=11_500_000)]
        assert df.reference_frame.eq('rig').all() and df.timestamp_us.eq(df.reference_frame_timestamp_us).all()
        rotation=quaternion_matrices(df[['orientation_x','orientation_y','orientation_z','orientation_w']].to_numpy())
        yaw=np.arctan2(rotation[:,1,0],rotation[:,0,0])
        boxes=np.column_stack((df[['center_x','center_y']].to_numpy(),yaw,df[['size_x','size_y']].to_numpy()))
        count=int(overlaps_many([0,0,0,4.8,2.],boxes).sum())
        assert count==item['raw_overlap_observations']
    for image in OUT.rglob('*.png'):
        with Image.open(image) as opened:
            opened.verify()
    for image in OUT.glob('*.jpg'):
        with Image.open(image) as opened:
            opened.verify()
    shutil.copy2(Path(__file__),OUT/'source/scripts/check_cpu_review_package.py')
    save_json(OUT/'camera_visual_review.json',dict(
        method='Assistant visual inspection of all 20 plots via contact sheet and all five full-size overlap panels; not independent human review',
        cases={
            '10bc947c-754d-4b76-8dbd-7b1924fec237':'A large delivery truck is visible very close on the right near the flagged times. This supports an other-actor scene context, but does not identify track 65 through projection or establish physical contact.',
            '16260e36-c171-43b6-8183-c3e53ca97b9a':'A box truck is visible directly ahead at all three times. The images do not by themselves validate the inferred rectangle penetration or track 92 identity.',
            '183d0abf-8a0a-4162-b34d-5093ed0fe104':'Highway scene with traffic ahead and to the left. No distinct vehicle is visually identifiable at the persistent near-rig label center; the hood is visible. This is consistent with, but does not prove, a self-label hypothesis.',
            '6a8314aa-2d7a-4b15-82eb-ef0cb82aafb5':'At the flagged time the roadway ahead is visible with parked vehicles along the right. No separate actor can be associated confidently with the near-rig label; one future-window observation is insufficient for identity.',
            '81ff3581-b6ea-4c06-bfc8-8a299158a5d9':'Night scene with motion blur and roadside vehicles. The two-observation near-rig track cannot be associated confidently with a separate actor from the front image.'},
        limitation='Camera frames have no calibrated track-to-image overlay. Absence of an identifiable actor in this view is not proof of absence or self-labeling.'))
    summary = dict(status='PACKAGE_CHECKS_PASSED_PHYSICAL_COLLISIONS_UNRESOLVED',dev_clips=300,
                   coverage=sanity['coverage'],overlap_clips=5,scored_clips=242,overlap_rate=5/242,
                   extractor_plots=20,overlap_plots=5,original_preserved=True,non_obstacle_fields_unchanged=True,
                   raw_overlap_controls_reproduced=True,camera_timestamps_within_100ms=True,
                   prepared_case_order_preserved=True,archive_export_roundtrip_verified=True,
                   automated_checks_only=True)
    save_json(OUT/'package_validation.json',summary)
    text='''CPU realignment and camera review package - November 21, 2026

The pinned CPU realignment processed all 300 fixed dev clips. Coverage is
242 complete, 33 partial and 25 unavailable (KeyError recorded by the prepared
reader). Missing coverage is excluded from scoring, never treated as safe.
Five of 242 complete clips overlap (2.07%). This is an unvalidated planar
overlap diagnostic, not a verified physical collision rate.

START HERE
extractor_contact_sheet.jpg: overview of all 20 extractor plots.
extractor_plots/: full-size timestamped front-camera/future/speed/offset plots.
overlap_contact_sheet.jpg and overlaps/: camera and geometric case diagnostics.
overlap_categories.csv/json: suggested categories and per-track evidence.
sanity_report.json: complete coverage counts and five flagged cases.
status.json and provenance.json: realignment provenance and rendering choices.
package_validation.json: reproducible package checks.
aligned_dev_ground_truth.jsonl.gz: full aligned dev export, losslessly compressed.
evidence/: hash-verified raw obstacle labels and earlier raw-frame controls.
source/: exact scripts/geometry/extractor source used for this package.
MANIFEST.json: byte sizes and SHA256 for every other package file.

CASE SELECTION AND CAMERA POLICY
The only existing prepared 20-clip list found was configs/week4_20_clips.txt,
the perturbation dev list. Those exact IDs and order were reused for the
requested extractor diagnostics; no distinct 20-case extractor list was found.
These 20 cases do not replace the earlier stratified 30-example human review.
Only camera_front_wide_120fov is decoded, using the pinned SDK closest-before
policy. Each plot records target and actual timestamps, within 100ms.
The saved future and canonical extractor are used without any model inference.

OVERLAP CATEGORIES (SUGGESTIONS, NOT ACTOR IDENTIFICATION)
183d0abf: possible ego/self label; automobile track 125 has 63 raw overlaps,
63 observations, a median center about 1.39m ahead and 0.002m left of rig,
and only 0.035m maximum XY displacement from its median.
6a8314aa: possible ego/self label or transient label artifact; automobile
track 471 has one observation. Persistence and actor identity are unproven.
81ff3581: possible ego/self label or transient label artifact; automobile
track 227 has two observations. This is insufficient to establish persistence.
10bc947c and 16260e36: heavy-truck actor labels (tracks 65 and 92).
Suggested category: other-actor overlap with box/reference/footprint ambiguity.
Do not apply an automobile self-label filter to these cases.

All five overlap directly in raw timestamp-local rig coordinates. Alignment
or interpolation cannot be the sole explanation. The camera images provide
scene context, but no calibrated track-to-image projection or identity proof
is claimed. The centered 4.8m x 2.0m ego rectangle remains an assumption.
Vehicle dimensions do not by themselves establish the rig-to-body offset.
No boxes were filtered and no footprints, labels or thresholds were changed.
Raw overlap/control observation counts above refer to the 5.2-11.5s future
window. The raw-track plots show the full logged clip, so they may contain
more observations than those future-window counts. Camera visual observations
and their limits are recorded separately in camera_visual_review.json.

REVIEW STILL NEEDED
Confirm actor identities and provider frame/self-label semantics before any
correction or validated collision claim. The completed user reviews are in extractor_review.csv, overlap_review.csv
and user_review_summary.json. Owen marked cases 9 and 19 as left turns and
all other extractor labels correct. Owen judges all five overlaps to be
label/geometry errors or very close vehicles, not physical collisions.
These are user visual judgments; independent provider validation and exact
cause identification remain unestablished. Labels and geometry are unchanged.

SHARING
Share the sibling ZIP with the team. It contains this whole directory.
Nothing was sent, uploaded, committed or pushed by the packaging scripts.
For a repeat render, install physical-ai-av==0.2.0 plus numpy, pandas, Pillow
and matplotlib, then run python -m scripts.build_cpu_review_package from
the project root with pinned dataset access. The rendering script can resume
completed extractor plots. Run python -m scripts.check_cpu_review_package to
recompute integrity/coverage/raw controls and rebuild the archive.
'''
    (OUT/'README.txt').write_text(text,encoding='utf-8')
    files={p.relative_to(OUT).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p))
           for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'}
    save_json(OUT/'MANIFEST.json',dict(files=files))
    archive=OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file(): z.write(path,arcname=OUT.name+'/'+path.relative_to(OUT).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files)+1
        for name,entry in files.items():
            assert hashlib.sha256(z.read(OUT.name+'/'+name)).hexdigest()==entry['sha256']
    archive.with_suffix('.zip.sha256.txt').write_text(digest(archive)+'  '+archive.name+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Verified archive:',archive,'bytes:',archive.stat().st_size)


if __name__=='__main__':
    main()
