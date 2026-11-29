"""Planar footprint proxy for aligned boxes; raw dataset decoding is separate.

Boxes use [x, y, yaw_radians, length, width] in ego_at_t0, metres. Missing
box observations are not empty scenes. Tracks must cover the target times.
"""
import numpy as np

WEEK5_FALLBACK_FOOTPRINT = (1.4, 4.8, 2.0)


def ego_box(xy, heading, footprint):
    offset, length, width = footprint
    center = np.asarray(xy) + offset * np.array([np.cos(heading), np.sin(heading)])
    return [*center, heading, length, width]


def trajectory_headings(rotations):
    matrices = np.asarray(rotations, dtype=float)
    if (matrices.shape != (64, 3, 3) or not np.isfinite(matrices).all()
            or not np.allclose(matrices @ matrices.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(matrices), 1, atol=1e-4)):
        raise ValueError('Expected 64 proper finite trajectory rotation matrices')
    return np.arctan2(matrices[:, 1, 0], matrices[:, 0, 0])


def validate_boxes(boxes):
    boxes = np.asarray(boxes, dtype=float)
    if boxes.shape[-1:] != (5,) or not np.isfinite(boxes).all():
        raise ValueError('Expected finite boxes ending in [x,y,yaw,length,width]')
    if np.any(boxes[..., 3:] <= 0):
        raise ValueError('Box dimensions must be positive')
    return boxes


def transform_boxes(boxes, ego_xy, ego_yaw):
    """Transform world boxes using the world pose of the ego origin at t0."""
    boxes = validate_boxes(boxes).copy()
    origin = np.asarray(ego_xy, dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all() or not np.isfinite(ego_yaw):
        raise ValueError('Expected finite planar ego pose')
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    boxes[..., :2] = (boxes[..., :2] - origin) @ np.array([[c, -s], [s, c]])
    boxes[..., 2] = (boxes[..., 2] - ego_yaw + np.pi) % (2*np.pi) - np.pi
    return boxes


def interpolate_track(times_us, boxes, target_us):
    """Interpolate one persistent track, never across absent observations."""
    times, target = np.asarray(times_us), np.asarray(target_us)
    boxes = validate_boxes(boxes)
    if (times.ndim != 1 or len(times) < 2 or boxes.shape != (len(times), 5)
            or target.ndim != 1 or not len(target) or not np.isfinite(times).all()
            or not np.isfinite(target).all() or np.any(np.diff(times) <= 0)
            or np.any(np.diff(target) <= 0)):
        raise ValueError('Expected strictly increasing observed and target timestamps')
    if target.min() < times[0] or target.max() > times[-1]:
        raise ValueError('Track does not cover target timestamps; no extrapolation')
    # shortcut: gaps over 0.2s are rejected, revisit after actual box cadence is verified.
    index = np.clip(np.searchsorted(times, target, side='right'), 1, len(times)-1)
    exact = np.isin(target, times)
    if np.any((times[index] - times[index-1] > 200_000) & ~exact):
        raise ValueError('Missing observations across interpolation gap')
    values = boxes.copy()
    # Rectangles are invariant under a half-turn; do not invent a 90-degree
    # intermediate footprint when an autolabel flips its forward direction.
    values[:, 2] = np.unwrap(2*values[:, 2])/2
    return np.column_stack([np.interp(target, times, values[:, j]) for j in range(5)])


def overlaps(first, second):
    """Separating-axis rectangle overlap; touching edges count as collision."""
    first, second = validate_boxes(first), validate_boxes(second)
    if first.shape != (5,) or second.shape != (5,):
        raise ValueError('Expected two individual boxes')
    def axes(box):
        c, s = np.cos(box[2]), np.sin(box[2])
        return np.array([[c, s], [-s, c]])
    a, b = axes(first), axes(second)
    for axis in np.vstack((a, b)):
        radius_a = np.abs(a @ axis) @ (first[3:] / 2)
        radius_b = np.abs(b @ axis) @ (second[3:] / 2)
        if abs((second[:2] - first[:2]) @ axis) > radius_a + radius_b + 1e-10:
            return False
    return True


def collision_flag(trajectory, headings, boxes_by_time, *, footprint=(0.0, 4.8, 2.0)):
    """Check all 64 future footprints; headings must come from recorded rotations."""
    xyz, yaw = np.asarray(trajectory, dtype=float), np.asarray(headings, dtype=float)
    if (xyz.shape not in ((64, 2), (64, 3)) or yaw.shape != (64,)
            or not np.isfinite(xyz).all() or not np.isfinite(yaw).all()
            or len(boxes_by_time) != 64):
        raise ValueError('Expected finite 64-waypoint trajectory, headings and aligned boxes')
    collision = False
    for xy, heading, boxes in zip(xyz[:, :2], yaw, boxes_by_time):
        if boxes is None:
            raise ValueError('Missing boxes cannot be counted as an empty scene')
        boxes = np.asarray(boxes, dtype=float)
        if boxes.size == 0:
            continue
        boxes = validate_boxes(boxes)
        if boxes.ndim != 2:
            raise ValueError('Expected one list of boxes per timestamp')
        collision |= bool(overlaps_many(ego_box(xy, heading, footprint), boxes).any())
    return bool(collision)


def overlaps_many(ego, boxes):
    """The same four separating axes, vectorized over the logged obstacles."""
    ego, boxes=validate_boxes(ego),validate_boxes(boxes)
    if ego.shape!=(5,) or boxes.ndim!=2:raise ValueError('Expected one ego box and a box matrix')
    u=np.array([np.cos(ego[2]),np.sin(ego[2])]);v=np.array([-u[1],u[0]])
    bu=np.column_stack((np.cos(boxes[:,2]),np.sin(boxes[:,2])))
    bv=np.column_stack((-bu[:,1],bu[:,0]));delta=boxes[:,:2]-ego[:2]
    eps=1e-10
    return ((np.abs(delta@u)<=ego[3]/2+(boxes[:,3]*np.abs(bu@u)+boxes[:,4]*np.abs(bv@u))/2+eps)
        &(np.abs(delta@v)<=ego[4]/2+(boxes[:,3]*np.abs(bu@v)+boxes[:,4]*np.abs(bv@v))/2+eps)
        &(np.abs(np.sum(delta*bu,axis=1))<=boxes[:,3]/2+(ego[3]*np.abs(bu@u)+ego[4]*np.abs(bu@v))/2+eps)
        &(np.abs(np.sum(delta*bv,axis=1))<=boxes[:,4]/2+(ego[3]*np.abs(bv@u)+ego[4]*np.abs(bv@v))/2+eps))
