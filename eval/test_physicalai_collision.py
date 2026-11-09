from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from eval.physicalai_collision import prepare_clip, check_ground_truth, motion_interpolator
import pytest


def test_dictionary_motion_reader_and_bounds():
    df = pd.DataFrame(dict(timestamp_us=[0,1_000_000],x=[0.,2.],y=0.,z=0.,
                           qx=0.,qy=0.,qz=0.,qw=1.))
    reader = motion_interpolator({'egomotion.offline':df})
    state = reader([500_000])
    np.testing.assert_allclose(state.pose.translation,[[1.,0.,0.]])
    with pytest.raises(ValueError,match='outside recorded'):
        reader([-1])


def test_unknown_motion_schema_has_useful_error():
    with pytest.raises(ValueError,match='Columns:'):
        motion_interpolator({'egomotion.offline':pd.DataFrame({'other':[1]})})


def moving_ego(times):
    seconds = np.asarray(times)/1e6
    position = np.column_stack((seconds,np.zeros((len(seconds),2))))
    return SimpleNamespace(pose=SimpleNamespace(translation=position,
        rotation=Rotation.from_euler('z',np.zeros(len(seconds)))))


def test_moving_rig_boxes_become_static_in_t0_frame():
    times = np.arange(5_000_000,11_600_001,100_000)
    df = pd.DataFrame(dict(timestamp_us=times,reference_frame_timestamp_us=times,
        track_id='car',reference_frame='rig',center_x=20-times/1e6,
        center_y=0.,center_z=0.,size_x=4.,size_y=2.,
        orientation_x=0.,orientation_y=0.,orientation_z=0.,orientation_w=1.))
    prepared = prepare_clip({'obstacle.offline':df},moving_ego,
                            ego_center_offset_rig=[0,0,0])
    assert prepared['diagnostics']['unavailable_steps'] == 0
    np.testing.assert_allclose([b[0][0] for b in prepared['boxes_by_step']],14.9)
    np.testing.assert_allclose(prepared['trajectory'][:,0],np.arange(1,65)/10)
    assert check_ground_truth(prepared)['collision'] is False


def test_track_gap_excludes_clip_instead_of_false_safe():
    times = np.array([5_100_000,11_600_000])
    df = pd.DataFrame(dict(timestamp_us=times,reference_frame_timestamp_us=times,
        track_id='car',reference_frame='rig',center_x=100.,center_y=0.,center_z=0.,
        size_x=4.,size_y=2.,orientation_x=0.,orientation_y=0.,orientation_z=0.,orientation_w=1.))
    prepared = prepare_clip(df,moving_ego,ego_center_offset_rig=[0,0,0])
    assert check_ground_truth(prepared)['status'] == 'excluded_missing_coverage'
