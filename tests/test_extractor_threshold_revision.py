import csv
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import importlib.util
HISTORICAL=Path('submission/week4/student-d/threshold-revision/comparison_1m/selection/traj_intent.py')
spec=importlib.util.spec_from_file_location('comparison_extractor',HISTORICAL)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
extract_traj_intent=module.extract_traj_intent


class ThresholdRevisionTests(unittest.TestCase):
    def test_only_approved_labels_change_and_all_saved_futures_reproduce(self):
        root=Path('submission/week4/student-d/threshold-revision')
        def labels(path):
            with path.open() as f:return {r['clip_id']:(r['long'],r['lat']) for r in csv.DictReader(f)}
        before=labels(root/'before/configs/gt_intents.csv');after=labels(root/'comparison_1m/configs/gt_intents.csv')
        self.assertEqual(set(before),set(after))
        changed=[c for c in before if before[c]!=after[c]]
        self.assertEqual(len(changed),162)
        for clip in changed:
            self.assertEqual(before[clip][0],after[clip][0])
            self.assertTrue(before[clip][1].startswith('NUDGE_'))
            self.assertEqual(after[clip][1],'UNKNOWN')
        saved=np.load('submission/week4/student-d/gt_trajectories.npz',allow_pickle=False)
        for clip,path,speed in zip(saved['clip_ids'],saved['trajectories'],saved['speeds']):
            intent=extract_traj_intent(path,float(speed))
            self.assertEqual(after[str(clip)],(intent['long'],intent['lat']))

    def test_signed_nudge_gap_and_exact_one_meter_boundary(self):
        for sign in [-1,1]:
            for peak,expected in [(.49,'KEEP'),(.5,'UNKNOWN'),(.999,'UNKNOWN'),(1.,'NUDGE_LEFT' if sign==1 else 'NUDGE_RIGHT')]:
                lateral=np.r_[np.zeros(8),np.linspace(0,sign*peak,24),np.linspace(sign*peak,0,24),np.zeros(8)]
                path=np.column_stack((np.arange(1,65),lateral))
                self.assertEqual(extract_traj_intent(path,10)['lat'],expected)

    def test_approval_preserves_source_and_no_false_reviewer_signoff(self):
        root=Path('submission/week4/student-d/threshold-revision')
        source=root/'Student_D_proposed_threshold_decisions_original.csv'
        self.assertEqual(source.read_bytes(),(root/'comparison_1m/configs/extractor_threshold_decisions.csv').read_bytes())
        approval=json.loads((root/'comparison_1m/configs/extractor_threshold_approval.json').read_text())
        self.assertEqual(approval['status'],'APPLIED_ON_USER_INSTRUCTION')
        self.assertEqual(approval['source_csv_sha256'],hashlib.sha256(source.read_bytes()).hexdigest())
        with source.open() as f:
            for row in csv.DictReader(f):
                self.assertFalse(row['reviewer1_name'] or row['reviewer2_name'] or row['decision_date'])

    def test_complete_dev_selector_rerun_uses_new_extractor_and_preserves_baselines(self):
        root=Path('submission/week4')
        result=json.loads((root/'report-inputs/selection_model1_k16_t06.json').read_text())
        old=json.loads((root/'student-d/threshold-revision/before/submission/week4/report-inputs/selection_model1_k16_t06.json').read_text())
        self.assertEqual(result['clips'],300)
        self.assertEqual(result['source_sha256']['extractor'],hashlib.sha256(Path('selection/traj_intent.py').read_bytes()).hexdigest())
        self.assertEqual(result['source_sha256']['parser'],old['source_sha256']['parser'])
        self.assertEqual(result['confidence']['failure_threshold_m'],2.95)
        before={r['clip_id']:r for r in old['per_clip']}
        for variant,expected in [('V0',0),('V1',0),('V2',0)]:
            self.assertEqual(sum(r['selections'][variant]['sample_id']!=before[r['clip_id']]['selections'][variant]['sample_id'] for r in result['per_clip']),expected)
