"""Export pinned real ground-truth intents/futures using the official CPU loader.

No model inference or camera decoding occurs. Run in the official Python 3.12
environment and choose a fresh output directory. A partial export
has failed/interrupted status and must not be treated as the 1,300-clip result.
"""
import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selection.traj_intent import extract_traj_intent
ROOT = Path(__file__).resolve().parents[1]


def load_ground_truth(clip_id, t0_us, avdi):
    """Use the official ego-frame transformation without decoding unused cameras."""
    motion = avdi.get_clip_feature(clip_id, avdi.features.LABELS.EGOMOTION, maybe_stream=True)
    history = motion(t0_us + np.arange(-15, 1, dtype=np.int64) * 100_000)
    future = motion(t0_us + np.arange(1, 65, dtype=np.int64) * 100_000)
    origin = np.asarray(history.pose.translation)[-1]
    rotation = np.asarray(history.pose.rotation.as_matrix())[-1]
    data = dict(clip_id=clip_id, t0_us=t0_us)
    for name, state in [('history', history), ('future', future)]:
        data[f'ego_{name}_xyz'] = ((np.asarray(state.pose.translation) - origin) @ rotation)[None, None]
        data[f'ego_{name}_rot'] = np.einsum('ij,tjk->tik', rotation.T, state.pose.rotation.as_matrix())[None, None]
    return data


def read_clips(paths):
    clips = []
    for path in paths:
        with Path(path).open(newline="") as stream:
            for row in csv.DictReader(stream):
                clip, t0 = row.get("clip_id", "").strip(), int(row["t0_us"])
                if not clip or t0 <= 1_600_000:
                    raise ValueError("Each clip needs an ID and t0_us after 1.6 seconds")
                clips.append((clip, t0))
    if not clips or len({clip for clip, _ in clips}) != len(clips):
        raise ValueError("Manifests must contain distinct nonempty clip IDs")
    return clips


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def ground_truth_row(clip, t0, data):
    history, future = array(data["ego_history_xyz"]), array(data["ego_future_xyz"])
    if history.ndim != 4 or history.shape[:2] != (1, 1) or history.shape[2] < 2 or history.shape[3] != 3:
        raise ValueError("Expected history shape (1,1,T,3), T>=2")
    if future.shape != (1, 1, 64, 3) or not np.isfinite(history).all() or not np.isfinite(future).all():
        raise ValueError("Expected finite history and future shape (1,1,64,3)")
    if data.get("clip_id") != clip or data.get("t0_us") != t0:
        raise ValueError("Loader returned a different clip or timestamp")
    trajectory = future[0, 0]
    # Official history is sampled at 0.1 s; use planar speed to match the extractor.
    speed = float(np.linalg.norm(history[0, 0, -1, :2] - history[0, 0, -2, :2]) / .1)
    intent = extract_traj_intent(trajectory, speed)
    row = dict(clip_id=clip, t0_us=t0, frame="ego_at_t0", time_step_s=.1,
               trajectory=trajectory.tolist(), current_speed=speed,
               long=intent["long"], lat=intent["lat"], diagnostics=intent["diagnostics"])
    if "ego_future_rot" in data:
        rotation = array(data["ego_future_rot"])
        if rotation.shape != (1, 1, 64, 3, 3) or not np.isfinite(rotation).all():
            raise ValueError("Expected finite future rotation shape (1,1,64,3,3)")
        row["trajectory_rotation"] = rotation[0, 0].tolist()
    return row


def export_ground_truth(clips, revision, output_dir, loader, avdi, manifest_paths=()):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Dataset revision must be a pinned 40-character commit hash")
    if getattr(avdi, "revision", None) != revision:
        raise ValueError("Dataset interface revision differs from the pin")
    if not clips or len({clip for clip, _ in clips}) != len(clips):
        raise ValueError("Clip IDs must be distinct and nonempty")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    status = dict(status="running", dataset_revision=revision, requested_clips=len(clips),
                  successful_clips=0, failures=0, source_sha256={})
    paths = [Path(__file__), Path(inspect.getfile(extract_traj_intent)), *map(Path, manifest_paths)]
    loader_path = inspect.getsourcefile(loader)
    if loader_path and Path(loader_path).exists():
        paths.append(Path(loader_path))
    for path in paths:
        status["source_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    def save_status():
        (output_dir / "status.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
    save_status()
    try:
        with (output_dir / "gt_intents.csv").open("x", newline="") as labels, \
                (output_dir / "ground_truth.jsonl").open("x") as futures, \
                (output_dir / "errors.jsonl").open("x") as errors:
            writer = csv.DictWriter(labels, fieldnames=["clip_id", "long", "lat"])
            writer.writeheader()
            for clip, t0 in clips:
                try:
                    row = ground_truth_row(clip, t0, loader(clip, t0_us=t0, avdi=avdi))
                    row["dataset_revision"] = revision
                    if hasattr(avdi,'get_clip_feature'):
                        try:
                            from eval.obstacles import align_obstacles
                            raw=avdi.get_clip_feature(clip,'obstacle.offline',maybe_stream=True)
                            if isinstance(raw,dict):raw=raw['obstacle.offline']
                            motion=avdi.get_clip_feature(clip,avdi.features.LABELS.EGOMOTION,maybe_stream=True)
                            row.update(align_obstacles(raw,motion,t0))
                        except Exception as error:
                            row.update(obstacle_status='unavailable',obstacle_error_type=type(error).__name__)
                    encoded = json.dumps(row, allow_nan=False) + "\n"
                    writer.writerow({name: row[name] for name in writer.fieldnames})
                    futures.write(encoded)
                    labels.flush()
                    futures.flush()
                    status["successful_clips"] += 1
                except Exception as exc:
                    status["failures"] += 1
                    # Omit exception text, which may contain signed URLs or auth details.
                    errors.write(json.dumps(dict(clip_id=clip, t0_us=t0, error_type=type(exc).__name__)) + "\n")
                    errors.flush()
                save_status()
        status["status"] = "failed" if status["failures"] else "complete"
    except BaseException:
        status["status"] = "interrupted"
        raise
    finally:
        save_status()
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    from scripts.audit_splits import audit
    audit()
    manifests = [ROOT / "configs/splits/dev.csv", ROOT / "configs/splits/test.csv"]
    clips = read_clips(manifests)
    if len(clips) != 1300:
        raise ValueError("Expected all 1,300 fixed split clips")
    revision_file = ROOT / "configs/dataset_revision.txt"
    revision = revision_file.read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("configs/dataset_revision.txt must contain a commit hash")
    import physical_ai_av
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface(revision=revision)
    result = export_ground_truth(clips, revision, args.output_dir, load_ground_truth,
                                 avdi, [*manifests, revision_file])
    print(json.dumps(result, indent=2))
    return int(result["status"] != "complete")


if __name__ == "__main__":
    sys.exit(main())
