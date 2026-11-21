import unittest
import numpy as np
from eval.collision import overlaps, overlaps_many, transform_boxes, interpolate_track, collision_flag
from eval.confidence import risk_coverage


class CollisionTests(unittest.TestCase):
    def test_vectorized_overlap_matches_scalar_reference(self):
        rng=np.random.default_rng(42)
        boxes=np.column_stack((rng.normal(0,5,(100,2)),rng.uniform(-np.pi,np.pi,100),rng.uniform(.1,6,(100,2))))
        for angle in (0,.3,np.pi/2):
            ego=[0,0,angle,4.8,2]
            np.testing.assert_array_equal(overlaps_many(ego,boxes),[overlaps(ego,b) for b in boxes])
    def test_overlap_touching_separation_and_rotation(self):
        self.assertTrue(overlaps([0,0,0,4,2], [4,0,0,4,2]))
        self.assertFalse(overlaps([0,0,0,4,2], [4.1,0,0,4,2]))
        self.assertTrue(overlaps([0,0,0,4,2], [0,2,np.pi/2,4,2]))

    def test_world_transform(self):
        box = transform_boxes([[10,22,np.pi/2,4,2]], [10,20], np.pi/2)[0]
        np.testing.assert_allclose(box, [2,0,0,4,2], atol=1e-12)

    def test_interpolation_wrap_and_missing_times(self):
        boxes = [[0,0,np.deg2rad(179),4,2],[2,0,np.deg2rad(-179),4,2]]
        got = interpolate_track([0,200000], boxes, [100000])
        self.assertAlmostEqual(got[0,0],1)
        self.assertAlmostEqual(abs(got[0,2]),np.pi)
        with self.assertRaises(ValueError):interpolate_track([0,200000],boxes,[-1])
        with self.assertRaises(ValueError):interpolate_track([0,400000],boxes,[100000])
        same_rectangle=interpolate_track([0,200000],[[0,0,0,4,2],[0,0,np.pi,4,2]],[100000])
        self.assertAlmostEqual(np.sin(same_rectangle[0,2]),0)

    def test_proxy_requires_full_observations_even_after_hit(self):
        scenes = [[[0,0,0,4,2]]] + [[] for _ in range(63)]
        self.assertTrue(collision_flag(np.zeros((64,3)), np.zeros(64), scenes))
        scenes[-1] = None
        with self.assertRaises(ValueError):collision_flag(np.zeros((64,3)),np.zeros(64),scenes)
        self.assertFalse(collision_flag(np.zeros((64,3)),np.zeros(64),[[]]*64))


class ConfidenceTests(unittest.TestCase):
    def test_tied_groups_fallback_and_zero_coverage(self):
        result=risk_coverage([.8,.8,.2],[0,4,3],[3,0,0],2)
        self.assertEqual([r['retained_clips'] for r in result['curve']],[0,2,3])
        self.assertIsNone(result['curve'][0]['selected_failure_risk'])
        self.assertEqual(result['curve'][1]['fallback_failure_rate'],1/3)
        self.assertEqual(result['curve'][1]['selected_failure_risk'],.5)
        other=risk_coverage([.2,.8,.8],[3,4,0],[0,0,3],2)
        self.assertEqual(result,other)

    def test_bad_values_and_threshold_boundary(self):
        self.assertEqual(risk_coverage([1],[2],[2],2)['curve'][-1]['selected_failure_risk'],0)
        for args in [([2],[0],[0],2),([.5],[float('nan')],[0],2),([],[],[],2)]:
            with self.assertRaises(ValueError):risk_coverage(*args)
