import copy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scripts.inspect_real_inputs import check_inputs
from scripts.extract_gt_intents import load_ground_truth


class Tensor:
    def __init__(self,values):
        self.values=np.asarray(values);self.shape=self.values.shape;self.ndim=self.values.ndim
        self.dtype=self.values.dtype;self.device=SimpleNamespace(type='cpu')
    def cpu(self):return self
    def numpy(self):return self.values
    def tolist(self):return self.values.tolist()


class InputTests(unittest.TestCase):
    def test_egomotion_only_loader_transforms_at_t0(self):
        rotation=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        def motion(times):
            xyz=np.column_stack((np.full(len(times),10),20+np.asarray(times)/1e6,np.zeros(len(times))))
            return SimpleNamespace(pose=SimpleNamespace(translation=xyz,
                rotation=SimpleNamespace(as_matrix=lambda:np.tile(rotation,(len(times),1,1)))))
        avdi=SimpleNamespace(features=SimpleNamespace(LABELS=SimpleNamespace(EGOMOTION='egomotion')),
                             get_clip_feature=lambda *a,**k:motion)
        result=load_ground_truth('clip',5100000,avdi)
        np.testing.assert_allclose(result['ego_history_xyz'][0,0,-1],0,atol=1e-12)
        np.testing.assert_allclose(result['ego_future_xyz'][0,0,:,0],np.arange(1,65)/10,atol=1e-12)
        np.testing.assert_allclose(result['ego_future_rot'][0,0],np.tile(np.eye(3),(64,1,1)))

    def fixture(self):
        return dict(image_frames=Tensor(np.zeros((4,4,3,2,2),dtype=np.uint8)),
                    camera_indices=Tensor([0,1,2,6]),absolute_timestamps=Tensor(np.tile([4800000,4900000,5000000,5100000],(4,1))),
                    t0_us=5100000,ego_history_xyz=Tensor(np.zeros((1,1,16,3))),
                    ego_future_xyz=Tensor(np.zeros((1,1,64,3))))
    def test_shape_camera_frame_and_timestamp_guards(self):
        with patch.dict(sys.modules,{'torch':SimpleNamespace(Tensor=Tensor,uint8=np.dtype('uint8'))}):
            self.assertEqual(check_inputs(self.fixture())['frame'],'ego_at_t0')
            for field,value in [('camera_indices',Tensor([6,2,1,0])),
                                ('absolute_timestamps',Tensor(np.zeros((4,4)))),
                                ('image_frames',Tensor(np.zeros((4,4,3,2,2)))),
                                ('ego_history_xyz',Tensor(np.ones((1,1,16,3))))]:
                data=self.fixture();data[field]=value
                with self.subTest(field=field),self.assertRaises(ValueError):check_inputs(data)
