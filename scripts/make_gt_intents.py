"""Run the trajectory intent extractor on real ground-truth futures for all split clips.

Writes configs/gt_intents.csv (clip_id, long, lat) for the team and a diagnostics
file for threshold calibration. Run from the repo root:
    python -m scripts.make_gt_intents --dataset-revision <pinned-sha>
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import physical_ai_av
import scipy.spatial.transform as spt

from selection.traj_intent import extract_traj_intent

ROOT = Path(__file__).resolve().parents[1]
STEP_US = 100_000  # 10 Hz


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_future_and_speed(avdi, clip_id, t0_us):
    """Ego motion only. Same ego-frame transform as configs/load_physical_aiavdataset.py, no images."""
    egomotion = avdi.get_clip_feature(clip_id, avdi.features.LABELS.EGOMOTION, maybe_stream=True)
    history = egomotion(t0_us + np.array([-STEP_US, 0], dtype=np.int64)).pose
    future = egomotion(t0_us + STEP_US * np.arange(1, 65, dtype=np.int64)).pose

    t0_xyz = history.translation[-1].copy()
    t0_rot_inv = spt.Rotation.from_quat(history.rotation.as_quat()[-1]).inv()
    history_local = t0_rot_inv.apply(history.translation - t0_xyz)
    future_local = t0_rot_inv.apply(future.translation - t0_xyz)

    speed = float(np.linalg.norm(history_local[1, :2] - history_local[0, :2]) / 0.1)
    return future_local, speed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-revision", required=True, help="pinned HF dataset commit")
    p.add_argument("--limit", type=int, help="only the first N clips (smoke test)")
    a = p.parse_args()

    clips = [(r["clip_id"], int(r["t0_us"]), split)
             for split in ("dev", "test")
             for r in read(ROOT / f"configs/splits/{split}.csv")]
    if a.limit:
        clips = clips[:a.limit]
    else:
        assert len(clips) == 1300, f"expected 1300 clips, found {len(clips)}"

    avdi = physical_ai_av.PhysicalAIAVDatasetInterface(revision=a.dataset_revision)
    team, diagnostics, failures, saved = [], [], [], []
    for clip_id, t0_us, split in clips:
        try:
            future, speed = load_future_and_speed(avdi, clip_id, t0_us)
            result = extract_traj_intent(future[:, :2], speed)
        except Exception as error:
            failures.append({"clip_id": clip_id, "error": repr(error)})
            continue
        saved.append((clip_id, t0_us, future[:, :2], speed))
        team.append({"clip_id": clip_id, "long": result["long"], "lat": result["lat"]})
        diagnostics.append({"clip_id": clip_id, "t0_us": t0_us, "split": split,
                            "long": result["long"], "lat": result["lat"],
                            "current_speed_mps": speed, **result["diagnostics"]})

    write(ROOT / "configs/gt_intents.csv", team)
    write(ROOT / "selection/review/gt_intents_diagnostics.csv", diagnostics)
    if saved:
           np.savez_compressed(
               ROOT / "selection/review/gt_trajectories.npz",
               clip_ids=np.array([s[0] for s in saved]),
               t0_us=np.array([s[1] for s in saved]),
               trajectories=np.stack([s[2] for s in saved]),
               speeds=np.array([s[3] for s in saved]))
    if failures:
        write(ROOT / "selection/review/gt_intents_failures.csv", failures)
    print(f"Wrote {len(team)} labels, {len(failures)} failures")
    print("long:", dict(Counter(r["long"] for r in team)))
    print("lat: ", dict(Counter(r["lat"] for r in team)))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()