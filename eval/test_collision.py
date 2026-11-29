import numpy as np
import pytest
from eval.student_b_collision import overlaps, interpolate_track, collision_flags, boxes_to_t0


def test_rectangle_overlap_rotation_and_contact():
    assert overlaps([0,0,4,2,0],[3,0,2,2,0])
    assert not overlaps([0,0,4,2,0],[3.1,0,2,2,0])
    assert overlaps([0,0,4,2,0],[0,2,4,1,np.pi/2])
    assert not overlaps([0,0,4,2,0],[0,4,4,1,np.pi/2])


def test_yaw_interpolation_takes_short_path_and_does_not_extrapolate():
    boxes = [[0,0,4,2,np.deg2rad(179)],[2,0,4,2,np.deg2rad(-179)]]
    result = interpolate_track([0,.2],boxes,[-.1,.1,.3])
    assert np.isnan(result[[0,2]]).all()
    assert result[1,0] == pytest.approx(1)
    assert abs(result[1,4]) == pytest.approx(np.pi)
    assert np.isnan(interpolate_track([0,1],boxes,[.5])).all()


def test_rigid_transform():
    result = boxes_to_t0([[1,0,4,2,0]],[[0,-1],[1,0]],[2,3])
    np.testing.assert_allclose(result[0,:2],[2,4])
    assert result[0,4] == pytest.approx(np.pi/2)


def test_stationary_collision_and_missing_frames():
    trajectory = np.zeros((64,2))
    boxes = [[] for _ in range(64)]
    assert not collision_flags(trajectory,boxes).any()
    boxes[30] = [[0,0,1,1,0]]
    assert collision_flags(trajectory,boxes).sum() == 1
    boxes[0] = None
    with pytest.raises(ValueError,match='Missing obstacle'):
        collision_flags(trajectory,boxes)


def test_rectangle_half_turn_flip_does_not_invent_perpendicular_box():
    # 0 and pi describe the same rectangle, not a physical 180-degree turn.
    boxes = [[0, 0, 6, 1, 0], [0, 0, 6, 1, np.pi]]
    midpoint = interpolate_track([0, .2], boxes, [.1])[0]
    np.testing.assert_allclose(abs(np.cos(midpoint[4])), 1, atol=1e-12)
    assert not overlaps(midpoint, [0, 2, 1, 1, 0])


def test_overlap_is_invariant_to_common_rigid_frame_change():
    first = np.array([1., 2., 4.8, 2., .4])
    for second in ([3, 2, 4, 2, -.2], [10, 12, 4, 2, .7]):
        pair = np.array([first, second])
        angle = 1.1
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        moved = boxes_to_t0(pair, rotation, [123., -53.])
        assert overlaps(*pair) == overlaps(*moved)
