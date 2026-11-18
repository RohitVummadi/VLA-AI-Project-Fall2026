"""Align the observed PhysicalAI obstacle.offline rig-frame schema to ego t0.

Schema verified in the pinned dataset by scripts.inspect_real_inputs. Track
visibility is bounded by its logged observations; missing temporal coverage
is explicitly excluded from collision scoring.
"""
from collections import defaultdict
import numpy as np
from eval.collision import ego_box, interpolate_track, overlaps


def quaternion_matrices(quaternions):
    q=np.asarray(quaternions,dtype=float)
    if q.ndim!=2 or q.shape[1]!=4 or not np.isfinite(q).all():
        raise ValueError('Expected finite xyzw quaternion rows')
    norms=np.linalg.norm(q,axis=1)
    if not np.allclose(norms,1,atol=1e-3):raise ValueError('Non-unit obstacle orientation')
    x,y,z,w=(q/norms[:,None]).T
    return np.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                     2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),axis=1).reshape(-1,3,3)


def align_obstacles(table, motion, t0_us, *, footprint=None):
    rows=table.to_dict('records') if hasattr(table,'to_dict') else list(table)
    if not rows:raise ValueError('No obstacle observations; empty is not verified free space')
    if any(r['reference_frame']!='rig' for r in rows):raise ValueError('Unverified obstacle reference frame')
    observed=np.asarray([r['timestamp_us'] for r in rows],dtype=np.int64)
    references=np.asarray([r['reference_frame_timestamp_us'] for r in rows],dtype=np.int64)
    if np.any(observed<0) or np.any(references<0):raise ValueError('Negative obstacle timestamp')
    centers=np.asarray([[r['center_x'],r['center_y'],r['center_z']] for r in rows])
    dimensions=np.asarray([[r['size_x'],r['size_y']] for r in rows])
    if not np.isfinite(centers).all() or not np.isfinite(dimensions).all() or np.any(dimensions<=0):
        raise ValueError('Invalid obstacle centers or footprint dimensions')
    box_rot=quaternion_matrices([[r['orientation_x'],r['orientation_y'],r['orientation_z'],r['orientation_w']] for r in rows])
    pose=motion(references).pose
    rotations=pose.rotation.as_matrix()
    world=np.einsum('nij,nj->ni',rotations,centers)+pose.translation
    origin=motion(np.array([t0_us],dtype=np.int64)).pose
    r0=origin.rotation.as_matrix()[0]
    local=(world-origin.translation[0])@r0
    local_rot=np.einsum('ij,njk,nkl->nil',r0.T,rotations,box_rot)
    yaw=np.arctan2(local_rot[:,1,0],local_rot[:,0,0])
    boxes=np.column_stack((local[:,:2],yaw,dimensions))
    targets=t0_us+np.arange(1,65,dtype=np.int64)*100_000
    scenes=[[] for _ in targets]
    coverage=np.ones(64,dtype=bool)
    # Without an observation event near a target, scene completeness is unknown.
    coverage &= np.array([np.min(np.abs(observed-t))<=100_000 for t in targets])
    tracks=defaultdict(list)
    for index,row in enumerate(rows):tracks[(str(row['source']),str(row['track_id']))].append(index)
    removed = []
    t0_ego = ego_box((0, 0), 0, footprint) if footprint is not None else None
    for track, indices in tracks.items():
        indices=sorted(indices,key=lambda i:observed[i])
        times=observed[indices]
        if np.any(np.diff(times)<=0):raise ValueError('Duplicate/non-increasing observations in one track')
        if t0_ego is not None and times[0] <= t0_us <= times[-1]:
            exact = np.flatnonzero(times == t0_us)
            if len(exact):
                t0_box = boxes[indices[exact[0]]]
            else:
                try:
                    t0_box = interpolate_track(times, boxes[indices], [t0_us])[0]
                except ValueError:
                    t0_box = None
            if t0_box is not None and overlaps(t0_ego, t0_box):
                removed.append(list(track))
                continue
        active=np.flatnonzero((targets>=times[0])&(targets<=times[-1]))
        if not len(active):continue
        if len(times)==1:
            for index in active:scenes[index].append(boxes[indices[0]].tolist())
            continue
        try:
            aligned=interpolate_track(times,boxes[indices],targets[active])
        except ValueError:
            coverage[active]=False
            continue
        for index,box in zip(active,aligned):scenes[index].append(box.tolist())
    result = dict(obstacle_boxes_by_time=[scene if valid else None for scene,valid in zip(scenes,coverage)],
                obstacle_timestamps_us=targets.tolist(),obstacle_frame='ego_at_t0',
                obstacle_status='complete' if coverage.all() else 'partial_temporal_coverage',
                obstacle_covered_waypoints=int(coverage.sum()),
                obstacle_sources=sorted({str(r['source']) for r in rows}))
    if footprint is not None:
        result.update(obstacle_ego_footprint=list(footprint), obstacle_excluded_t0_tracks=removed)
    return result
