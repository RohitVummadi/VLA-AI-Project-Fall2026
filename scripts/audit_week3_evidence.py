"""Reproduce report checks without modifying Student A/B branches or running a model."""

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/week3/evidence"
REVISIONS = {
    "student_a": "08d4cc22ad1c98e510550d235317c5d776027873",
    "student_b": "0056ecf87407b4f119905b62d408ebfe6c1608fc",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(name, command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    (OUT / f"{name}.log").write_text(result.stdout + result.stderr)
    return {"command": command, "cwd": str(cwd.relative_to(ROOT)),
            "exit_code": result.returncode, "log": f"{name}.log"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"research_date": "2026-10-25", "python": sys.version,
                "scope": "new local component checks, not earlier student runs or model evaluation",
                "audit_script_commit": None, "audit_script_sha256": sha256(Path(__file__)),
                "sources": {}, "runs": {}}
    for role, revision in REVISIONS.items():
        paths = git("ls-tree", "-r", "--name-only", revision).decode().splitlines()
        hashes = {}
        for name in paths:
            if not name.startswith(("sampling/", "configs/", "eval/")) or name.endswith(".gitkeep"):
                continue
            path = OUT / role / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(git("show", f"{revision}:{name}"))
            hashes[name] = sha256(path)
        manifest["sources"][role] = {"source_commit": revision, "sha256": hashes}

    manifest["runs"]["student_a_tests"] = run(
        "student_a_tests", [sys.executable, "-m", "unittest", "discover", "-s", "sampling",
                            "-p", "test_*.py"], OUT / "student_a")
    manifest["runs"]["student_b_tests"] = run(
        "student_b_tests", [sys.executable, "-m", "pytest", "eval/test_metrics.py", "-q"],
        OUT / "student_b")
    manifest["runs"]["student_e_tests"] = run(
        "student_e_tests", [sys.executable, "-m", "pytest", "perturb/test_perturb.py", "-q"], ROOT)
    manifest["runs"]["student_e_grid"] = run(
        "student_e_grid", [sys.executable, "-m", "scripts.perturb_grid", "--seed", "4420",
                           "--output", "artifacts/perturb/example_grid.png"], ROOT)

    split_ids, distributions = {}, {}
    for split in ("dev", "test"):
        path = OUT / "student_b/configs/splits" / f"{split}.csv"
        rows = list(csv.DictReader(io.StringIO(path.read_text())))
        counts = {"stop_or_deceleration": 0, "turn_or_lane_change": 0, "both": 0, "neither": 0}
        pairs = []
        for row in rows:
            flags = [row[key] for key in ("is_stop_or_deceleration", "is_turn_or_lane_change")]
            assert all(flag in ("True", "False") for flag in flags)
            stop, turn = [flag == "True" for flag in flags]
            counts["stop_or_deceleration"] += stop
            counts["turn_or_lane_change"] += turn
            counts["both"] += stop and turn
            counts["neither"] += not (stop or turn)
            pairs.append((row["clip_id"], row["t0_us"]))
        split_ids[split] = {row["clip_id"] for row in rows}
        distributions[split] = {"rows": len(rows), "unique_clip_ids": len(split_ids[split]),
                                "unique_clip_timestamps": len(set(pairs)), "counts": counts,
                                "percent": {k: v * 100 / len(rows) for k, v in counts.items()}}
    manifest["split_audit"] = distributions
    manifest["overlapping_dev_test_clip_ids"] = len(split_ids["dev"] & split_ids["test"])

    spec = importlib.util.spec_from_file_location("report_metrics", OUT / "student_b/eval/metrics.py")
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    prediction = np.zeros((1, 64, 2))
    prediction[0, :, 0] = np.arange(1, 65) * 0.1
    scores = metrics.trajectory_metrics(prediction, np.zeros_like(prediction))
    expected = {"ade_1s": 0.55, "fde_1s": 1.0, "ade_3s": 1.55,
                "fde_3s": 3.0, "ade_6.4s": 3.25, "fde_6.4s": 6.4}
    for key, value in expected.items():
        np.testing.assert_allclose(scores[key], value)
    manifest["known_answer_ramp_m"] = {k: float(v[0]) for k, v in scores.items()}
    manifest["student_e_source_commit"] = None
    manifest["student_e_sha256"] = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in [ROOT / "perturb/perturb.py", ROOT / "perturb/test_perturb.py",
                     ROOT / "scripts/perturb_grid.py", ROOT / "artifacts/perturb/example_grid.png"]
    }
    figures = ROOT / "eval/reports/week3/figures"
    figures.mkdir(exist_ok=True)
    with Image.open(ROOT / "artifacts/perturb/example_grid.png") as grid:
        for row, kind in enumerate(("gaussian_noise", "darkening", "brightening",
                                    "motion_blur", "fog", "jpeg")):
            panels = Image.new("RGB", (960, 600), "white")
            for column in range(4):
                x, y = column * 480, 65 + row * 300
                panels.paste(grid.crop((x, y, x + 480, y + 300)),
                             ((column % 2) * 480, (column // 2) * 300))
            panels.save(figures / f"{kind}.png")
    manifest["figure_sha256"] = {p.name: sha256(p) for p in figures.glob("*.png")}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"runs": manifest["runs"], "splits": distributions,
                      "overlap": manifest["overlapping_dev_test_clip_ids"],
                      "ramp": manifest["known_answer_ramp_m"]}, indent=2))
    if any(run["exit_code"] for run in manifest["runs"].values()):
        raise SystemExit("A component check failed; inspect logs before reporting results.")


if __name__ == "__main__":
    main()
