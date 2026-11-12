import csv
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from selection.traj_intent import extract_traj_intent
from eval.collision import overlaps,transform_boxes

ROOT=Path('submission/week4')

class CoownerFinalizationTests(unittest.TestCase):
    def test_reconciliation_matches_all_original_disputed_fields(self):
        summary=json.loads((ROOT/'student-d/adeniyi-review/comparison_summary.json').read_text())
        expected={(r['clip_id'],field):r['adeniyi_'+field] for r in summary['all_comparisons'] for field in ['long','lat'] if r['adeniyi_'+field]!='yes'}
        with (ROOT/'report-inputs/calibration/review_reconciliation.csv').open() as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),25)
        self.assertEqual({(r['clip_id'],r['field']):r['adeniyi_original_judgment'] for r in rows},expected)
        digest=hashlib.sha256(Path('selection/traj_intent.py').read_bytes()).hexdigest()
        self.assertTrue(all(r['joint_final_judgment']=='yes' and r['decision_date']=='2026-11-11' and r['extractor_sha256']==digest for r in rows))

    def test_restored_extractor_and_labels_match_reviewed_source(self):
        saved=np.load(ROOT/'student-d/gt_trajectories.npz',allow_pickle=False)
        with Path('configs/gt_intents.csv').open() as stream:labels={r['clip_id']:(r['long'],r['lat']) for r in csv.DictReader(stream)}
        self.assertEqual(len(labels),1300)
        for clip,path,speed in zip(saved['clip_ids'],saved['trajectories'],saved['speeds']):
            result=extract_traj_intent(path,float(speed))
            self.assertEqual(labels[str(clip)],(result['long'],result['lat']))
        self.assertEqual(hashlib.sha256(Path('selection/traj_intent.py').read_bytes()).hexdigest(),'3c8bda4ea25e0b78a618c851f86187b794300fd5abcabc61a75f783ee46fafbf')
        with Path('configs/extractor_threshold_decisions.csv').open() as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),14)
        self.assertTrue(all(r['final_value']==r['starting_value'] for r in rows))
        self.assertEqual(next(r['final_value'] for r in rows if r['parameter']=='nudge_peak_min_m'),'0.5')

    def test_overlap_is_invariant_under_common_rigid_transform(self):
        boxes=np.array([[0,0,.3,4.8,2],[2,1,-.7,3,2],[10,-3,1.4,2,1]])
        for yaw in [0,.7,-2.1]:
            moved=transform_boxes(boxes,[15,-7],yaw)
            for i in range(3):
                for j in range(3):self.assertEqual(overlaps(boxes[i],boxes[j]),overlaps(moved[i],moved[j]))
