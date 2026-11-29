import unittest
from types import SimpleNamespace
import numpy as np
from eval.obstacles import align_obstacles, quaternion_matrices


class ObstacleTests(unittest.TestCase):
    def motion(self,times):
        n=len(times)
        return SimpleNamespace(pose=SimpleNamespace(translation=np.column_stack((np.asarray(times)/1e6,np.zeros((n,2)))),
            rotation=SimpleNamespace(as_matrix=lambda:np.tile(np.eye(3),(n,1,1)))))
    def rows(self):
        return [dict(timestamp_us=int(t),reference_frame_timestamp_us=int(t),reference_frame='rig',
                     source='verified-test',track_id='one',center_x=10-t/1e6,center_y=0,center_z=0,
                     size_x=4,size_y=2,orientation_x=0,orientation_y=0,orientation_z=0,orientation_w=1)
                for t in np.arange(0,7_000_001,100000)]
    def test_moving_rig_becomes_stationary_obstacle_at_t0(self):
        result=align_obstacles(self.rows(),self.motion,500000)
        self.assertEqual(result['obstacle_status'],'complete')
        self.assertEqual(result['obstacle_covered_waypoints'],64)
        for scene in result['obstacle_boxes_by_time']:
            np.testing.assert_allclose(scene[0],[9.5,0,0,4,2])
    def test_rotation_and_unverified_frames(self):
        matrix=quaternion_matrices([[0,0,np.sqrt(.5),np.sqrt(.5)]])[0]
        np.testing.assert_allclose(matrix@np.array([1,0,0]),[0,1,0],atol=1e-12)
        rows=self.rows();rows[0]['reference_frame']='unknown'
        with self.assertRaisesRegex(ValueError,'frame'):align_obstacles(rows,self.motion,500000)

    def test_excludes_a_whole_t0_track_and_keeps_a_later_track(self):
        rows = self.rows()
        rows += [dict(row, track_id='self', center_x=1.4) for row in list(rows)]
        rows += [dict(row, track_id='later', center_x=6) for row in self.rows()
                 if row['timestamp_us'] > 500000]
        aligned = align_obstacles(rows, self.motion, 500000, footprint=(1.4, 4.8, 2.0))
        self.assertEqual(aligned['obstacle_excluded_t0_tracks'], [['verified-test', 'self']])
        self.assertTrue(all(len(scene) == 2 for scene in aligned['obstacle_boxes_by_time']))
    def test_missing_temporal_coverage_and_invalid_quaternion(self):
        rows=self.rows()[:10]
        result=align_obstacles(rows,self.motion,500000)
        self.assertEqual(result['obstacle_status'],'partial_temporal_coverage')
        self.assertIsNone(result['obstacle_boxes_by_time'][-1])
        with self.assertRaises(ValueError):quaternion_matrices([[0,0,0,0]])
