import unittest

from selection.label_trajectories import label_samples


class LabelTrajectoriesTests(unittest.TestCase):
    def fixture(self):
        meta = dict(clip_id='a', frame='ego_at_t0', time_step_s=.1,
                    t0_us=5100000, dataset_revision='revision')
        sample = dict(meta, sample_id=0, seed=42, temperature=.8, model='test',
                      reasoning_text='keep lane', trajectory=[[0, 0, 0]] * 64,
                      runtime_s=1, log_prob=None, perturbation=None)
        truth = dict(meta, current_speed=3)
        return sample, truth

    def test_uses_prediction_and_recorded_speed(self):
        sample, truth = self.fixture()
        calls = []
        def extractor(trajectory, speed):
            calls.append((trajectory, speed))
            return dict(long='STOP', lat='KEEP')
        labels = label_samples([sample], [truth], extractor)
        self.assertEqual(calls, [(sample['trajectory'], 3)])
        self.assertEqual(labels, [dict(clip_id='a', sample_id=0, long='STOP', lat='KEEP')])

    def test_missing_speed_and_misalignment_rejected(self):
        for field, value in [('current_speed', None), ('current_speed', -1),
                             ('dataset_revision', 'other')]:
            sample, truth = self.fixture()
            truth[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                label_samples([sample], [truth])


if __name__ == '__main__':
    unittest.main()
