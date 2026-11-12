import unittest
from unittest.mock import Mock

import numpy as np

from scripts.run_untouched_perturbation import keep_original_k8


class UntouchedPerturbationTests(unittest.TestCase):
    def test_records_invalid_slots_without_retry_or_mutation(self):
        cot = np.full((1, 1, 8), 'valid', dtype=object)
        cot[0, 0, 1] = ''
        cot[0, 0, 3] = ' '
        result = (np.zeros((1, 1, 8, 64, 3)), np.zeros((1, 1, 8, 64, 3, 3)), {'cot': cot})
        infer = Mock(side_effect=AssertionError('No additional draw allowed'))
        events = []
        returned, calls = keep_original_k8(result, 8, infer, events.append, 'clip', 43)
        self.assertIs(returned, result)
        self.assertEqual(calls, 0)
        infer.assert_not_called()
        self.assertEqual([e['sample_id'] for e in events], [1, 3])
        self.assertEqual(cot[0, 0, 3], ' ')

    def test_valid_draw_stays_unchanged(self):
        result = (np.zeros((1, 1, 8, 64, 3)), np.zeros((1, 1, 8, 64, 3, 3)),
                  {'cot': np.full((1, 1, 8), 'valid')})
        infer, record = Mock(), Mock()
        returned, calls = keep_original_k8(result, 8, infer, record, 'clip', 43)
        self.assertIs(returned, result)
        self.assertEqual(calls, 0)
        infer.assert_not_called()
        record.assert_not_called()


if __name__ == '__main__':
    unittest.main()
