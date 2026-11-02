"""Audit existing split manifests without editing them."""
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_split(name):
    path = ROOT / "configs/splits" / f"{name}.csv"
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    required = {"clip_id", "t0_us", "is_stop_or_deceleration", "is_turn_or_lane_change"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path}: missing required rows or columns")
    clips = [row["clip_id"] for row in rows]
    if any(not clip for clip in clips) or len(set(clips)) != len(clips):
        raise ValueError(f"{path}: empty or duplicate clip IDs")
    if any(row["t0_us"] != "5100000" for row in rows):
        raise ValueError(f"{path}: unexpected prediction origin")
    for row in rows:
        if any(row[key] not in ("True", "False") for key in required - {"clip_id", "t0_us"}):
            raise ValueError(f"{path}: labels must be True or False")
    stops = sum(row["is_stop_or_deceleration"] == "True" for row in rows)
    turns = sum(row["is_turn_or_lane_change"] == "True" for row in rows)
    both = sum(row["is_stop_or_deceleration"] == row["is_turn_or_lane_change"] == "True" for row in rows)
    return {"rows": len(rows), "clip_ids": set(clips), "stop_or_deceleration": stops,
            "stop_percent": 100 * stops / len(rows), "turn_or_lane_change": turns,
            "turn_percent": 100 * turns / len(rows), "both": both}


def audit():
    dev, test = read_split("dev"), read_split("test")
    freeze_path = ROOT / "configs/splits/freeze.json"
    frozen = False
    if freeze_path.exists():
        freeze = json.loads(freeze_path.read_text())
        for name in ("dev.csv", "test.csv"):
            digest = hashlib.sha256((ROOT / "configs/splits" / name).read_bytes()).hexdigest()
            if freeze["sha256"].get(name) != digest:
                raise ValueError(f"Frozen split changed: {name}")
        frozen = True
    return {"dev": {k: v for k, v in dev.items() if k != "clip_ids"},
            "test": {k: v for k, v in test.items() if k != "clip_ids"},
            "overlap_clip_ids": len(dev["clip_ids"] & test["clip_ids"]),
            "frozen": frozen, "label_source_verified": False}


if __name__ == "__main__":
    import json
    print(json.dumps(audit(), indent=2))
