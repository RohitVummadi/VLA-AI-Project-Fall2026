import unittest
from scripts.calibrate_extractor import select_examples, split_flags, GROUPS


class CalibrationExamplesTests(unittest.TestCase):
    def test_split_turn_flag_includes_lane_changes_but_not_nudges(self):
        self.assertEqual(split_flags(dict(long='STOP',lat='LANE_CHANGE_LEFT')),(True,True))
        self.assertEqual(split_flags(dict(long='MAINTAIN',lat='NUDGE_RIGHT')),(False,False))
    def test_six_groups_no_duplicate_and_shortage_is_exposed(self):
        rows=[]
        for group in GROUPS:
            for i in range(5):
                long=group if group in ('STOP','DECELERATE') else 'MAINTAIN'
                lat=group if group.startswith('TURN_') else 'NUDGE_LEFT' if group=='NUDGE_LANE_CHANGE' else 'KEEP'
                rows.append(dict(clip_id=f'{group}{i}',long=long,lat=lat))
        examples,missing=select_examples(rows)
        self.assertEqual(len(examples),30);self.assertFalse(missing)
        self.assertEqual(len({r['clip_id'] for _,r in examples}),30)
        self.assertEqual(examples,select_examples(list(reversed(rows)))[0])
        examples,missing=select_examples([])
        self.assertEqual(sum(missing.values()),30)
