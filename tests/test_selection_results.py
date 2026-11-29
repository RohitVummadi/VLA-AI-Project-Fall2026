import unittest
from test_headroom import fixture
from eval.selection_results import evaluate_selections


class SelectionResultsTests(unittest.TestCase):
    def test_selected_ids_metrics_and_fallback_join(self):
        samples, default, gt, manifest = fixture()
        for row in gt: row['current_speed'] = 0
        parser = lambda text: dict(long='UNSPECIFIED',lat='KEEP')
        result = evaluate_selections(samples,default,gt,manifest,parser,2)
        self.assertEqual(result['clips'],2)
        self.assertEqual(set(result['selection_metrics']),{'V0','V1','V2'})
        self.assertEqual(result['confidence']['curve'][0]['fallback_failure_rate'],1)
        self.assertEqual(result['confidence']['curve'][-1]['coverage'],1)
        self.assertIsNone(result['says_stop_but_not_extracted_stop']['rate'])
        self.assertIsNone(result['default_says_stop_but_not_extracted_stop']['rate'])
        self.assertGreaterEqual(result['default_mean_field_agreement'],0)
        self.assertEqual(result['selection_strata']['all']['clips'],2)
        self.assertIsNotNone(result['selection_strata']['all']['methods']['V2']['paired_minus_default_95ci']['ade_6.4s'])
        self.assertIn('field_agreement',result['per_clip'][0]['selections']['V2'])
        self.assertIn('Unavailable',result['collisions']['status'])

    def test_week5_variants_have_paired_comparisons_with_v0(self):
        samples, default, gt, manifest = fixture()
        for row in gt:
            row['current_speed'] = 0
        def parser(_):
            return dict(long='UNSPECIFIED', lat='KEEP')
        result = evaluate_selections(samples, default, gt, manifest, parser, 2, week5=True)
        methods = result['selection_strata']['all']['methods']
        self.assertEqual(set(methods), {'V0', 'V1', 'V2', 'V3', 'V3b', 'V4', 'V5'})
        for variant in ('V3', 'V3b', 'V4', 'V5'):
            paired = methods[variant]['paired_minus_v0_95ci']['ade_6.4s']
            self.assertAlmostEqual(paired['mean_difference'],
                                   methods[variant]['metrics']['ade_6.4s'] - methods['V0']['metrics']['ade_6.4s'])

    def test_no_current_speed_guess(self):
        samples,default,gt,manifest=fixture()
        with self.assertRaisesRegex(ValueError,'current_speed'):
            evaluate_selections(samples,default,gt,manifest,lambda _: {},2)

    def test_collision_join_and_gt_sanity_gate(self):
        import numpy as np
        samples,default,gt,manifest=fixture()
        rotation=np.tile(np.eye(3),(64,1,1)).tolist()
        for row in samples+default: row['trajectory_rotation']=rotation
        for row in gt:
            row.update(current_speed=0,trajectory_rotation=rotation,obstacle_frame='ego_at_t0',
                       obstacle_timestamps_us=(5100000+np.arange(1,65)*100000).tolist(),
                       obstacle_boxes_by_time=[[[0,0,0,4,2]]]*64)
        parser=lambda _:dict(long='UNSPECIFIED',lat='KEEP')
        result=evaluate_selections(samples,default,gt,manifest,parser,2)
        self.assertEqual(result['collisions']['status'],'GT_SANITY_FAILED')
        self.assertEqual(result['collisions']['covered_clips'],2)
        self.assertEqual(result['collisions']['ground_truth_collision_rate'],1)
        gt[0]['obstacle_timestamps_us'][0]+=1
        with self.assertRaisesRegex(ValueError,'timestamps'):
            evaluate_selections(samples,default,gt,manifest,parser,2)
