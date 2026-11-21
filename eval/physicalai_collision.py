"""Adapter for PhysicalAI obstacle.offline rig-frame DataFrames.

Uses full 3D ego/box rotations before planar projection. Raw box timestamps
are microseconds. No model predictions, camera frames or test data are read.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from types import SimpleNamespace

from eval.student_b_collision import collision_flags, interpolate_track


def motion_interpolator(raw):
    """Normalize callable SDK readers or dict/DataFrame pose tables.

    Only named schemas are accepted. Timestamp columns are in microseconds.
    Translation is linear and orientation uses quaternion SLERP. Queries
    outside recorded coverage raise instead of silently extrapolating.
    """
    if callable(raw):
        return raw
    if isinstance(raw, dict):
        if 'egomotion.offline' not in raw:
            raise ValueError(f'Expected egomotion.offline table; got keys {list(raw)}')
        raw = raw['egomotion.offline']
    if callable(raw):
        return raw
    columns = list(getattr(raw, 'columns', []))
    time_name = next((c for c in ('timestamp_us','timestamp') if c in columns), None)
    schemas = [(['x','y','z'], ['qx','qy','qz','qw']),
               (['position_x','position_y','position_z'],
                ['orientation_x','orientation_y','orientation_z','orientation_w']),
               (['translation_x','translation_y','translation_z'],
                ['rotation_x','rotation_y','rotation_z','rotation_w'])]
    schema = next((s for s in schemas if set(s[0]+s[1]).issubset(columns)), None)
    if time_name is None or schema is None:
        raise ValueError(f'Unsupported offline egomotion schema. Columns: {columns}')
    xyz_names, quat_names = schema
    df = raw.sort_values(time_name)
    times = df[time_name].to_numpy(dtype=float)
    xyz = df[xyz_names].to_numpy(dtype=float)
    quat = df[quat_names].to_numpy(dtype=float)
    if (len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or not np.isfinite(xyz).all() or not np.isfinite(quat).all()):
        raise ValueError('Invalid offline egomotion values or duplicate timestamps')
    relative = (times-times[0])/1e6
    slerp = Slerp(relative, Rotation.from_quat(quat))
    def query(timestamps):
        queries = np.atleast_1d(np.asarray(timestamps,float))
        if not np.isfinite(queries).all() or np.any(queries<times[0]) or np.any(queries>times[-1]):
            raise ValueError('Egomotion query outside recorded time coverage')
        seconds = (queries-times[0])/1e6
        translation = np.column_stack([np.interp(seconds,relative,xyz[:,i]) for i in range(3)])
        return SimpleNamespace(pose=SimpleNamespace(translation=translation,rotation=slerp(seconds)))
    return query


def prepare_clip(raw_obstacles, egomotion, t0_us=5_100_000, max_gap_s=.25,
                 ego_center_offset_rig=None):
    """Return GT and aligned boxes plus coverage diagnostics.

    ego_center_offset_rig must be an explicitly supplied xyz offset from rig
    origin to footprint center. Zero is a provisional assumption, not a
    verified vehicle calibration. Egomotion must use the same rig/world
    convention as obstacle.offline (use egomotion.offline).
    Track births/deaths are not extrapolated. Gaps in an active track mark
    affected frames unavailable. Entire-scene availability additionally
    requires a raw observation within half max_gap_s of each query.
    """
    if ego_center_offset_rig is None:
        raise ValueError('Supply an explicit rig-to-ego-center offset (xyz meters)')
    offset = np.asarray(ego_center_offset_rig,float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError('Invalid ego center offset')
    df = raw_obstacles['obstacle.offline'] if isinstance(raw_obstacles,dict) else raw_obstacles
    columns = ['timestamp_us','track_id','center_x','center_y','center_z',
               'size_x','size_y','orientation_x','orientation_y','orientation_z',
               'orientation_w','reference_frame','reference_frame_timestamp_us']
    if not set(columns).issubset(df.columns) or df.empty:
        raise ValueError('Missing obstacle columns or empty obstacle data')
    if not df.reference_frame.eq('rig').all():
        raise ValueError('Only rig-frame obstacle boxes are supported')
    if df.track_id.isna().any() or df.duplicated(['track_id','timestamp_us']).any():
        raise ValueError('Missing track IDs or duplicate track timestamps')
    numeric = df[[c for c in columns if c not in ('track_id','reference_frame')]].to_numpy(float)
    if not np.isfinite(numeric).all() or (df[['size_x','size_y']].to_numpy() <= 0).any():
        raise ValueError('Nonfinite values or invalid box dimensions')
    egomotion = motion_interpolator(egomotion)
    t0 = egomotion(np.array([t0_us],dtype=np.int64))
    origin = np.asarray(t0.pose.translation)[0]
    inverse = t0.pose.rotation[0].inv()
    ref_times = df.reference_frame_timestamp_us.to_numpy(dtype=np.int64)
    poses = egomotion(ref_times)
    centers = df[['center_x','center_y','center_z']].to_numpy(float)
    world_centers = poses.pose.rotation.apply(centers) + poses.pose.translation
    local_centers = inverse.apply(world_centers-origin)
    quat = df[['orientation_x','orientation_y','orientation_z','orientation_w']].to_numpy(float)
    rotations = inverse * poses.pose.rotation * Rotation.from_quat(quat)
    forward = rotations.apply(np.tile([1.,0.,0.],(len(df),1)))
    yaw = np.arctan2(forward[:,1],forward[:,0])
    boxes = np.column_stack((local_centers[:,:2],df[['size_x','size_y']].to_numpy(),yaw))
    relative_times = (df.timestamp_us.to_numpy(float)-t0_us)/1e6
    queries = np.arange(1,65)/10
    aligned = [[] for _ in queries]
    nearest = np.min(np.abs(relative_times[:,None]-queries),axis=0)
    missing = nearest > max_gap_s/2
    omitted_active = np.zeros(64,dtype=int)
    # groupby.indices contains positional indices, independent of DataFrame index labels.
    for indices in df.groupby('track_id').indices.values():
        indices = np.asarray(indices)
        indices = indices[np.argsort(relative_times[indices])]
        times = relative_times[indices]
        sampled = interpolate_track(times,boxes[indices],queries,max_gap_s)
        valid = np.isfinite(sampled).all(axis=1)
        active = (queries >= times[0]) & (queries <= times[-1])
        omitted_active += active & ~valid
        for step in np.flatnonzero(valid):
            aligned[step].append(sampled[step].tolist())
    missing |= omitted_active > 0
    for step in np.flatnonzero(missing):
        aligned[step] = None
    future = egomotion(t0_us + np.arange(1,65,dtype=np.int64)*100_000)
    centers_world = future.pose.translation + future.pose.rotation.apply(np.tile(offset,(64,1)))
    gt = inverse.apply(centers_world-origin)
    future_rotations = inverse * future.pose.rotation
    forward = future_rotations.apply(np.tile([1.,0.,0.],(64,1)))
    headings = np.arctan2(forward[:,1],forward[:,0])
    diagnostics = dict(raw_rows=len(df), tracks=int(df.track_id.nunique()),
                       unavailable_steps=int(missing.sum()),
                       missing_active_track_steps=int(omitted_active.sum()),
                       ego_center_offset_rig=offset.tolist(), max_gap_s=max_gap_s)
    return dict(trajectory=gt, headings=headings, boxes_by_step=aligned,
                diagnostics=diagnostics)


def check_ground_truth(prepared):
    """Score only clips with complete accepted coverage; retain exclusions."""
    if prepared['diagnostics']['unavailable_steps']:
        return dict(status='excluded_missing_coverage', collision=None,
                    **prepared['diagnostics'])
    flags = collision_flags(prepared['trajectory'],prepared['boxes_by_step'],prepared['headings'])
    return dict(status='scored',collision=bool(flags.any()),
                collision_times_s=((np.flatnonzero(flags)+1)/10).tolist(),
                **prepared['diagnostics'])
