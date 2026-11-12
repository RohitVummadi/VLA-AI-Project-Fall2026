"""Provisional trajectory-to-intent extractor for 64 ego-frame waypoints."""
import numpy as np


def extract_traj_intent(trajectory, current_speed):
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 2 or trajectory.shape[0] != 64 or trajectory.shape[1] not in (2, 3):
        raise ValueError("trajectory must have shape (64, 2) or (64, 3)")
    if not np.isfinite(trajectory).all() or not np.isfinite(current_speed) or current_speed < 0:
        raise ValueError("trajectory and current_speed must be finite; speed must be nonnegative")

    xy = trajectory[:, :2]
    points = np.vstack((np.zeros((1, 2)), xy))
    speeds = np.linalg.norm(np.diff(points, axis=0), axis=1) * 10
    speed_change = float(speeds[-1] - current_speed)
    stopped = np.convolve((speeds < .5).astype(int), np.ones(10, dtype=int), mode="valid")
    smoothed = np.convolve(speeds, np.ones(5) / 5, mode="valid")
    max_speed_drop = float(max(0, (smoothed[:-20] - smoothed[20:]).max()))
    # Match B's split rules, including vehicles that are already stationary.
    longitudinal = ("STOP" if np.any(stopped == 10) else
                    "DECELERATE" if max_speed_drop >= 2 else
                    "ACCELERATE" if speed_change > 1 else "MAINTAIN")

    first, last = xy[4] - xy[0], xy[-1] - xy[-5]
    if np.linalg.norm(first) < 1e-6 or np.linalg.norm(last) < 1e-6:
        heading_change = 0.0
    else:
        a0, a1 = np.arctan2(first[1], first[0]), np.arctan2(last[1], last[0])
        heading_change = float(np.degrees((a1 - a0 + np.pi) % (2 * np.pi) - np.pi))
    offset = float(xy[-1, 1])
    peak_offset = float(xy[np.argmax(np.abs(xy[:, 1])), 1])
    distance = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    lateral = ("TURN_LEFT" if heading_change >= 30 and distance >= 5 else
               "TURN_RIGHT" if heading_change <= -30 and distance >= 5 else
               "LANE_CHANGE_LEFT" if 2 <= offset <= 5 and abs(heading_change) < 20 else
               "LANE_CHANGE_RIGHT" if -5 <= offset <= -2 and abs(heading_change) < 20 else
               # At exactly 2 m, an eligible lane change takes precedence.
               "NUDGE_LEFT" if .5 <= peak_offset <= 2 and abs(heading_change) < 15 else
               "NUDGE_RIGHT" if -2 <= peak_offset <= -.5 and abs(heading_change) < 15 else
               "KEEP" if abs(peak_offset) < .5 else "UNKNOWN")
    return {"long": longitudinal, "lat": lateral, "yield": False, "cause_entities": [],
            "diagnostics": {"minimum_speed_mps": float(speeds.min()),
                            "max_speed_drop_mps": max_speed_drop,
                            "distance_traveled_m": distance,
                            "stopped_for_1s": bool(np.any(stopped == 10)),
                            "final_speed_mps": float(speeds[-1]), "speed_change_mps": speed_change,
                            "heading_change_deg": heading_change, "lateral_offset_m": offset,
                            "peak_signed_lateral_offset_m": peak_offset}}
