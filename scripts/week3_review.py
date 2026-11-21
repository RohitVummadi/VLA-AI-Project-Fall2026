"""Check stored Week 3 evidence and regenerate labeled figures without dataset access."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from parsing.intent_v2 import parse_intent
from parsing.intent_v0 import parse_intent as parse_v0
from scripts.audit_splits import audit
from selection.traj_intent_v2 import extract_traj_intent

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    output = ROOT / "selection/review"
    figures = ROOT / "eval/reports/week3/figures"
    summary = {"scope": "Checks of supplied records, not fresh dataset or GPU experiments",
               "splits": audit(), "parser": {}, "source_sha256": {}}
    rows = read(ROOT / "parsing/annotations_review_v1.csv")
    assert len(rows) == 50 and len({r["reasoning_text"] for r in rows}) == 50
    for name, parser in [("v0", parse_v0), ("v2", parse_intent)]:
        predictions = [parser(r["reasoning_text"]) for r in rows]
        summary["parser"][name] = {
            key: sum(str(p[key]).lower() != r["reviewed_" + key].lower()
                     for p, r in zip(predictions, rows)) for key in ("long", "lat", "yield")}
        summary["parser"][name]["any_long_lat"] = sum(
            any(p[k] != r["reviewed_" + k] for k in ("long", "lat"))
            for p, r in zip(predictions, rows))
    summary["parser"]["v1_stored"] = {
        key: sum(r["proposed_" + key] != r["reviewed_" + key] for r in rows)
        for key in ("long", "lat", "yield")}
    summary["parser"]["v1_stored"]["any_long_lat"] = sum(
        any(r["proposed_" + k] != r["reviewed_" + k] for k in ("long", "lat")) for r in rows)
    summary["parser"]["v1_unknown_to_keep"] = sum(
        r["proposed_lat"] == "UNKNOWN" and r["reviewed_lat"] == "KEEP" for r in rows)
    summary["parser"]["limitations"] = "Rules adjusted on these same 50 texts; no held-out accuracy or reviewer attribution. Cause phrases not scored."
    keys = {(r["clip_id"], r["t0_us"], split) for split in ("dev", "test")
            for r in read(ROOT / f"configs/splits/{split}.csv")}
    validation = {}
    for name, column in [("split_label_audit_20261101_195624.csv", "labels_match"),
                         ("split_validation.csv", "status"),
                         ("box_availability.csv", "obstacle_offline_present")]:
        records = read(ROOT / "configs/splits/validation" / name)
        assert len(records) == 1300
        assert {(r["clip_id"], r["t0_us"], r["split"]) for r in records} == keys
        validation[name] = dict(Counter(r[column] for r in records))
    assert validation["split_label_audit_20261101_195624.csv"] == {"True": 1300}
    assert validation["split_validation.csv"] == {"passed": 1300}
    summary["published_validation"] = validation

    candidates = read(ROOT / "configs/splits/validation/maneuver_screening_checkpoint.csv")
    assert len(candidates) == 3141 and len({r["clip_id"] for r in candidates}) == 3141
    labels = []
    for r in candidates:
        assert all(r[k] in ("True", "False") for k in ("is_stop", "is_deceleration", "is_turn"))
        turn = r["is_turn"] == "True"
        long = "STOP" if r["is_stop"] == "True" else "DECELERATE" if r["is_deceleration"] == "True" else "UNKNOWN"
        lat = ("TURN_LEFT" if float(r["heading_change_deg"]) > 0 else "TURN_RIGHT") if turn else "UNKNOWN"
        labels.append({"clip_id": r["clip_id"], "t0_us": r["t0_us"], "long": long, "lat": lat,
                       "source": "B screening checkpoint; no raw-future replay"})
    with (output / "b_candidate_labels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=labels[0], lineterminator="\n")
        writer.writeheader(); writer.writerows(labels)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    counts = {}
    for ax, field, categories in [(axes[0], "long", ["STOP", "DECELERATE", "UNKNOWN"]),
                                  (axes[1], "lat", ["TURN_LEFT", "TURN_RIGHT", "UNKNOWN"])]:
        counts[field] = dict(Counter(r[field] for r in labels))
        values = [counts[field].get(k, 0) for k in categories]
        bars = ax.bar(categories, values, color="#356b83")
        ax.bar_label(bars); ax.set_ylim(0, max(values) * 1.15)
        ax.tick_params(axis="x", labelsize=8); ax.set_ylabel("Candidate clips")
    fig.suptitle("3,141 stored B screening records; UNKNOWN means not determined")
    fig.savefig(figures / "b_candidate_histogram.png", dpi=180); plt.close(fig)
    summary["candidate_labels"] = counts

    t = np.arange(1, 65) / 10
    s = t / 6.4
    shift = 3.5 * (3 * s**2 - 2 * s**3)
    angle = .8 * s
    examples = {"Straight": (10*t, 0*t, 10), "Stop": (np.minimum(10*t, 12), 0*t, 10),
                "Stationary": (0*t, 0*t, 0), "Decel": (10*t-.6*t*t, 0*t, 10),
                "Accel": (10*t+.2*t*t, 0*t, 10), "Left lane": (10*t, shift, 10),
                "Right lane": (10*t, -shift, 10), "Left turn": (50*np.sin(angle), 50*(1-np.cos(angle)), 6.25),
                "Right turn": (50*np.sin(angle), -50*(1-np.cos(angle)), 6.25)}
    fig, axes = plt.subplots(3, 3, figsize=(10, 9), layout="constrained")
    records = []
    for ax, (name, (x, y, speed)) in zip(axes.flat, examples.items()):
        result = extract_traj_intent(np.column_stack((x, y)), speed)
        ax.plot(x, y); ax.scatter([0], [0], s=10); ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{name}: {result['long']} / {result['lat']}", fontsize=9)
        ax.set_xlabel("Forward (m)"); ax.set_ylabel("Left (m)")
        records.append({"example": name, "source": "synthetic fixture", "proposed_long": result["long"],
                        "proposed_lat": result["lat"], "manual_long": "", "manual_lat": "", "review_notes": ""})
    assert records[2]["proposed_long"] == "STOP"
    fig.suptitle("Synthetic checks using B's stop/deceleration policy; no human review")
    fig.savefig(output / "synthetic_examples.png", dpi=160); plt.close(fig)
    (figures / "intent_review_synthetic.png").write_bytes((output / "synthetic_examples.png").read_bytes())
    with (output / "synthetic_examples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n"); writer.writeheader(); writer.writerows(records)
    for name in ["parsing/intent_v2.py", "selection/traj_intent_v2.py", "scripts/week3_review.py", "configs/Week3.ipynb"]:
        summary["source_sha256"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    (output / "week3_checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
