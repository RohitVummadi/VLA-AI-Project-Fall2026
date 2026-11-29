"""Week 5 extractor candidate using the existing trajectory labels."""
import numpy as np

from selection.traj_intent import extract_traj_intent as extract_v1


def extract_traj_intent(trajectory, current_speed):
    intent = extract_v1(trajectory, current_speed)
    diagnostics = intent['diagnostics']
    speed_drop = -diagnostics['speed_change_mps']
    if intent['long'] != 'STOP' and speed_drop >= max(2.0, 0.15 * current_speed):
        intent['long'] = 'DECELERATE'
    if intent['lat'].startswith('TURN_') and current_speed > 15:
        xy = np.asarray(trajectory)[:, :2]
        velocity = np.diff(xy, axis=0) / 0.1
        velocity = np.column_stack([np.convolve(axis, np.ones(5) / 5, mode='valid')
                                    for axis in velocity.T])
        speed = np.linalg.norm(velocity[:-1], axis=1)
        if np.all(speed > 1):
            acceleration = np.diff(velocity, axis=0) / 0.1
            lateral_accel = (velocity[:-1, 0] * acceleration[:, 1]
                             - velocity[:-1, 1] * acceleration[:, 0]) / speed
            peak_jerk = float(np.max(np.abs(np.diff(lateral_accel))) / 0.1)
            diagnostics['peak_lateral_jerk_mps3'] = peak_jerk
            # shortcut: 1 m/s³ is a candidate cutoff pending dev human review.
            if peak_jerk <= 1.0:
                intent['lat'] = 'KEEP_CURVE'
    return intent
