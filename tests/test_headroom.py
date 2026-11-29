import copy
import tempfile
import unittest
from pathlib import Path

from eval.headroom import dev_ground_truth, evaluate, read_dev_manifest, relative_improvement_ci


def fixture():
    samples, defaults, gt, manifest = [], [], [], []
    for clip in ('a', 'b'):
        common = dict(clip_id=clip, model='test', temperature=.8, top_p=.98,
                      base_seed=42, seed=10, frame='ego_at_t0', time_step_s=.1,
                      t0_us=5100000, model_revision_resolved='modelcommit',
                      dataset_revision='datasetcommit', attention='sdpa', cuda_graph=False,
                      reasoning_text='keep lane', log_prob=None, runtime_s=1, perturbation=None)
        samples += [dict(common, sample_id=0, trajectory=[[1, 0, 0]] * 64),
                    dict(common, sample_id=1, trajectory=[[0, 0, 0]] * 63 + [[10, 0, 0]])]
        defaults.append(dict(common, temperature=.6, sample_id=0, trajectory=[[3, 0, 0]] * 64))
        gt.append(dict(clip_id=clip, trajectory=[[0, 0, 0]] * 64, t0_us=5100000,
                       frame='ego_at_t0', time_step_s=.1, dataset_revision='datasetcommit'))
        manifest.append(dict(clip_id=clip, t0_us=5100000,
                             is_stop_or_deceleration=clip == 'a', is_turn_or_lane_change=clip == 'a'))
    return samples, defaults, gt, manifest


class HeadroomTests(unittest.TestCase):
    def test_relative_headroom_ci_uses_ratio_of_paired_means(self):
        result=relative_improvement_ci([2,4],[1,2])
        self.assertEqual(result['relative_improvement'],.5)
        self.assertEqual(result['ci_lower'],.5)
        self.assertEqual(result['ci_upper'],.5)
        self.assertIsNone(relative_improvement_ci([0,0],[0,0])['relative_improvement'])
    def test_oracle_uses_ade_at_full_horizon_for_every_metric(self):
        result = evaluate(*fixture())
        k1, k2 = result['curves']
        self.assertEqual(k1['strata']['all']['methods']['oracle_best_of_k']['ade_6.4s'], 1)
        scores = k2['strata']['all']['methods']
        self.assertEqual(scores['default_single_sample']['ade_6.4s'], 3)
        self.assertEqual(scores['oracle_best_of_k']['ade_6.4s'], 10/64)
        self.assertEqual(scores['oracle_best_of_k']['fde_6.4s'], 10)
        self.assertEqual(scores['oracle_per_metric_bound']['fde_6.4s'], 1)
        self.assertEqual(scores['oracle_per_metric_bound']['ade_6.4s'], 10/64)
        self.assertEqual(scores['oracle_best_of_k']['ade_1s'], 0)
        self.assertEqual(result['per_clip'][-1]['oracle_sample_id'], 1)
        self.assertEqual(result['clips_with_both_flags'], 1)
        self.assertEqual(k2['strata']['neither']['clips'], 1)
        self.assertIsNone(k2['strata']['neither']['oracle_minus_random_ade_6.4s_95ci'])

    def test_random_is_reproducible_and_ci_is_paired(self):
        result = evaluate(*fixture())
        self.assertEqual(result, evaluate(*fixture()))
        scores = result['curves'][-1]['strata']['all']
        random = scores['methods']['random_of_k_10_draws']['ade_6.4s']
        self.assertGreater(random, 10/64)
        self.assertLess(random, 1)
        self.assertAlmostEqual(scores['oracle_minus_random_ade_6.4s_95ci']['mean_difference'], 10/64-random)

    def test_misalignment_and_missing_ground_truth_rejected(self):
        for field, value in [('frame', 'world'), ('t0_us', 6000000),
                             ('time_step_s', .2), ('dataset_revision', 'other')]:
            args = fixture()
            args[2][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'alignment'):
                evaluate(*args)
        args = fixture()
        args[2].pop()
        with self.assertRaisesRegex(ValueError, 'exactly the dev'):
            evaluate(*args)

    def test_default_configuration_and_membership_rejected(self):
        args = fixture()
        args[1][0]['model'] = 'other'
        with self.assertRaises(ValueError):
            evaluate(*args)
        args = fixture()
        args[0].append(copy.deepcopy(args[0][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            evaluate(*args)

    def test_threshold_ties_are_exposed(self):
        threshold = evaluate(*fixture())['failure_threshold']
        self.assertEqual(threshold['starting_failure_rate'], 1)
        self.assertEqual(threshold['proposed_failure_rate'], 0)
        self.assertFalse(threshold['within_15_to_30_percent'])

    def test_repaired_random_and_oracle_use_only_real_sample_ids(self):
        samples, defaults, gt, manifest = fixture()
        samples[1]['sample_id'] = 4
        samples.pop(2)
        result = evaluate(samples, defaults, gt, manifest, requested_k=16)
        a, b = result['per_clip'][-2:]
        self.assertEqual(a['oracle_sample_id'], 4)
        self.assertLessEqual(set(a['random_sample_ids']), {0, 4})
        self.assertEqual(b['random_sample_ids'], [1] * 10)

    def test_cli_manifest_requires_300_distinct_dev_clips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'dev.csv'
            path.write_text('clip_id,t0_us,is_stop_or_deceleration,is_turn_or_lane_change\na,5100000,True,False\n')
            with self.assertRaisesRegex(ValueError, '300 distinct'):
                read_dev_manifest(path)

    def test_all_split_ground_truth_filters_dev_and_rejects_duplicates(self):
        _, _, gt, manifest = fixture()
        all_rows = gt + [{'clip_id': 'test-only-no-trajectory-read'}]
        self.assertEqual(dev_ground_truth(all_rows, manifest), gt)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            dev_ground_truth(all_rows + [all_rows[-1]], manifest)


if __name__ == '__main__':
    unittest.main()
