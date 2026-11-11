"""Planar collision proxy for boxes already expressed in the ego frame at t0.

Boxes are [center_x, center_y, length, width, yaw_radians]. Positions must
refer to rectangle centers. Touching boundaries count as overlap. This is
waypoint overlap, not continuous swept-volume collision detection.
"""
import numpy as np


def rectangle(box):
    box = np.asarray(box, dtype=float)
    if box.shape != (5,) or not np.isfinite(box).all() or np.any(box[2:4] <= 0):
        raise ValueError('Expected finite [x,y,length,width,yaw] with positive dimensions')
    x, y, length, width, yaw = box
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    corners = np.array([[1,1], [1,-1], [-1,-1], [-1,1]]) * [length/2, width/2]
    return corners @ rotation.T + [x,y]


def overlaps(first, second):
    """Separating-axis test for two oriented rectangles, including contact."""
    a, b = rectangle(first), rectangle(second)
    for polygon in (a,b):
        for edge in (polygon[1]-polygon[0], polygon[2]-polygon[1]):
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min()-1e-9 or pb.max() < pa.min()-1e-9:
                return False
    return True


def trajectory_headings(trajectory):
    """Use incoming segment heading; retain last heading while stationary.

    The t0 position is the origin and its heading is zero in the t0 frame.
    Prefer supplied ego orientation labels when available, especially for GT.
    """
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 2 or trajectory.shape[1] not in (2,3) or not np.isfinite(trajectory).all():
        raise ValueError('Expected finite N by 2/3 trajectory')
    deltas = np.diff(np.vstack(([0.,0.], trajectory[:,:2])), axis=0)
    heading, result = 0., []
    for delta in deltas:
        if np.linalg.norm(delta) > 1e-6:
            heading = float(np.arctan2(delta[1],delta[0]))
        result.append(heading)
    return np.asarray(result)


def interpolate_track(times, boxes, query_times, max_gap_s=0.25):
    """Interpolate ONE object's track in a fixed frame; never extrapolate.

    Returns boxes with NaN rows for unavailable timestamps. Unwrap yaw before
    interpolation. Caller must handle unavailable rows as missing, not safe.
    Times are seconds relative to t0. Do not interpolate across track IDs.
    """
    times, boxes, queries = np.asarray(times,float), np.asarray(boxes,float), np.asarray(query_times,float)
    if (times.ndim != 1 or not len(times) or boxes.shape != (len(times),5)
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or not np.isfinite(queries).all() or max_gap_s <= 0):
        raise ValueError('Invalid track times, shape, query or maximum gap')
    for box in boxes:
        rectangle(box)
    values = boxes.copy()
    # Rectangle footprints are invariant to a 180-degree heading reversal.
    # Unwrap doubled yaw to avoid inventing a perpendicular midpoint box.
    values[:,4] = np.unwrap(2 * values[:,4]) / 2
    output = np.full((len(queries),5), np.nan)
    for i,t in enumerate(queries):
        exact = np.flatnonzero(np.isclose(times,t,atol=1e-8,rtol=0))
        if len(exact):
            output[i] = values[exact[0]]
            continue
        right = np.searchsorted(times,t)
        if right == 0 or right == len(times) or times[right]-times[right-1] > max_gap_s:
            continue
        weight = (t-times[right-1])/(times[right]-times[right-1])
        output[i] = values[right-1]*(1-weight)+values[right]*weight
    return output


def collision_flags(trajectory, boxes_by_step, headings=None):
    """Return overlap flags for 64 waypoints through 6.4s.

    boxes_by_step must contain a list of boxes at each waypoint. None means
    unavailable and raises an error; [] means a verified empty scene.
    Trajectory locations must be ego rectangle centers; no axle offset is
    guessed. Ego dimensions are fixed to the assignment's 4.8m by 2.0m.
    """
    trajectory = np.asarray(trajectory,float)
    inferred = trajectory_headings(trajectory)
    if len(trajectory) != 64 or len(boxes_by_step) != 64:
        raise ValueError('Expected 64 trajectory steps and matching obstacle frames')
    headings = inferred if headings is None else np.asarray(headings,float)
    if headings.shape != (64,) or not np.isfinite(headings).all():
        raise ValueError('Expected 64 finite headings in radians')
    flags = []
    for point, yaw, obstacles in zip(trajectory, headings, boxes_by_step):
        if obstacles is None:
            raise ValueError('Missing obstacle frame cannot be scored as collision-free')
        ego = [*point[:2], 4.8, 2., yaw]
        flags.append(any(overlaps(ego,box) for box in obstacles))
    return np.asarray(flags,dtype=bool)


def boxes_to_t0(boxes, source_to_t0_rotation, source_to_t0_translation):
    """Apply an explicit planar rigid transform to box centers and headings.

    For world boxes use inverse t0 ego pose. For timestamp-local boxes compose
    that inverse with the ego pose at that timestamp BEFORE interpolation.
    """
    boxes = np.asarray(boxes,float)
    rotation = np.asarray(source_to_t0_rotation,float)
    translation = np.asarray(source_to_t0_translation,float)
    if (rotation.shape != (2,2) or translation.shape != (2,)
            or not np.isfinite(rotation).all() or not np.isfinite(translation).all()
            or not np.allclose(rotation.T@rotation,np.eye(2),atol=1e-6)
            or not np.isclose(np.linalg.det(rotation),1)):
        raise ValueError('Expected a planar rigid transform')
    if boxes.ndim != 2 or boxes.shape[1] != 5:
        raise ValueError('Expected N by 5 boxes')
    for box in boxes:
        rectangle(box)
    result = boxes.copy()
    result[:,:2] = boxes[:,:2] @ rotation.T + translation
    result[:,4] += np.arctan2(rotation[1,0],rotation[0,0])
    return result
