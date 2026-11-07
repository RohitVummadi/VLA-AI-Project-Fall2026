import unittest
import numpy as np
from scripts.check_gt_collisions import inspect


class GroundTruthCollisionTests(unittest.TestCase):
    def test_first_overlap_and_unknown_coverage(self):
        row=dict(clip_id='one',t0_us=5100000,obstacle_frame='ego_at_t0',obstacle_status='complete',
                 obstacle_timestamps_us=(5100000+np.arange(1,65)*100000).tolist(),
                 trajectory=np.zeros((64,3)).tolist(),trajectory_rotation=np.tile(np.eye(3),(64,1,1)).tolist(),
                 obstacle_boxes_by_time=[[],[[0,0,0,2,1]]]+[[]]*62)
        result=inspect([row,dict(clip_id='unknown',obstacle_status='unavailable')])
        self.assertEqual(result['covered_clips'],1)
        self.assertEqual(result['cases'][0]['future_step'],2)
        self.assertEqual(result['gt_collision_rate'],1)
        row['obstacle_timestamps_us'][0]+=1
        with self.assertRaises(ValueError):inspect([row])
