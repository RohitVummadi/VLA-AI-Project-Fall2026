"""Compare aligned clean and corrupted K-sample JSONL outputs on dev clips."""

import argparse
from collections import Counter
import hashlib
import importlib
import inspect
import json
from pathlib import Path

import numpy as np

from sampling.audit import audit
from sampling.benchmark import load_observations


def majority(rows, parser):
    intents = [
        (intent["long"], intent["lat"])
        for intent in (parser(row["reasoning_text"]) for row in rows)
    ]
    counts = Counter(intents)
    top = counts.most_common()
    return list(top[0][0]) if len(top) == 1 or top[0][1] > top[1][1] else None


def compare(clean_path, corrupt_path, clip_ids, *, condition, parser_spec=None):
    expected = set(clip_ids)
    if len(expected) != len(clip_ids) or not expected:
        raise ValueError("Clip manifest must contain distinct IDs")
    clean = audit(clean_path, 8, len(clip_ids), clip_ids)
    corrupt = audit(corrupt_path, 8, len(clip_ids), clip_ids)
    parser = None
    parser_hash = None
    if parser_spec:
        module, sep, function = parser_spec.partition(":")
        if not sep:
            raise ValueError("Parser must be module:function")
        parser = getattr(importlib.import_module(module), function)
        parser_hash = hashlib.sha256(Path(inspect.getfile(parser)).read_bytes()).hexdigest()

    per_clip = []
    total_seconds = {"clean": 0.0, "corrupt": 0.0}
    for clip in clip_ids:
        keys = sorted((key for key in clean if key[0] == clip), key=lambda k: k[1])
        if len(keys) != 8 or [k[1] for k in keys] != list(range(8)):
            raise ValueError(f"{clip}: expected sample IDs 0 through 7")
        a, b = [clean[k] for k in keys], [corrupt[k] for k in keys]
        for x, y in zip(a, b):
            if (x["perturbation"] is not None
                    or not isinstance(y["perturbation"], dict)
                    or y["perturbation"].get("type") != condition
                    or y["perturbation"].get("severity") != 2):
                raise ValueError(f"{clip}: wrong clean/corrupt condition")
            if any(x.get(field) != y.get(field) for field in (
                    "seed", "model", "temperature", "top_p", "base_seed",
                    "frame", "time_step_s", "t0_us", "max_generation_length",
                    "attention", "cuda_graph", "model_revision_resolved",
                    "dataset_revision", "software_versions", "upstream_python_source_sha256")):
                raise ValueError(f"{clip}: model, sampling settings, or data provenance differs")
        xyz_a = np.asarray([row["trajectory"] for row in a], dtype=np.float64)
        xyz_b = np.asarray([row["trajectory"] for row in b], dtype=np.float64)
        if xyz_a.shape != (8, 64, 3) or xyz_b.shape != (8, 64, 3):
            raise ValueError(f"{clip}: expected eight 64-by-3 trajectories")
        deviation = np.linalg.norm(xyz_a[:, :, :2] - xyz_b[:, :, :2], axis=-1)
        if not np.isfinite(deviation).all():
            raise ValueError(f"{clip}: nonfinite trajectory")
        result = {"clip_id": clip, "mean_xy_deviation_m": float(deviation.mean())}
        if parser:
            result.update(clean_majority=majority(a, parser),
                          corrupt_majority=majority(b, parser))
            result["majority_changed"] = (
                None if result["clean_majority"] is None or result["corrupt_majority"] is None
                else result["clean_majority"] != result["corrupt_majority"])
        per_clip.append(result)
        for label, rows in (("clean", a), ("corrupt", b)):
            # runtime_s is the whole-K clip latency repeated in all eight rows.
            total_seconds[label] += float(rows[0]["runtime_s"])
    summary = {
        "condition": condition, "clips": len(clip_ids), "k": 8,
        "input_sha256": {"clean": hashlib.sha256(Path(clean_path).read_bytes()).hexdigest(),
                         "corrupt": hashlib.sha256(Path(corrupt_path).read_bytes()).hexdigest()},
        "mean_xy_deviation_m": float(np.mean([r["mean_xy_deviation_m"] for r in per_clip])),
        "inference_gpu_hours": {key: value / 3600 for key, value in total_seconds.items()},
        "parser": parser_spec, "parser_sha256": parser_hash, "per_clip": per_clip,
        "note": "Deviation compares predictions, not error against ground truth.",
    }
    if parser:
        comparable = [r["majority_changed"] for r in per_clip if r["majority_changed"] is not None]
        summary["majority_comparable_clips"] = len(comparable)
        summary["majority_changed_clips"] = sum(comparable)
        summary["majority_change_rate"] = (
            sum(comparable) / len(comparable) if comparable else None)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean", type=Path, required=True)
    p.add_argument("--corrupt", type=Path, required=True)
    p.add_argument("--clips", type=Path, default=Path("configs/week4_20_clips.txt"))
    p.add_argument("--condition", choices=("gaussian_noise", "darkening", "fog"), required=True)
    p.add_argument("--parser", help="Explicit parser module:function; omit until frozen/validated")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    for path in (a.clean,a.corrupt):
        _,measurements=load_observations(path,8)
        malformed=path.with_suffix('.malformed.jsonl')
        if (any(row.get('k8_retry_calls',0)>0 for row in measurements)
                or malformed.exists() and malformed.read_text().strip()):
            raise ValueError('Recovered K8 slots are not untouched paired draws; preserve them as conditional diagnostics, not the requested paired result')
    clips = [line.strip() for line in a.clips.read_text().splitlines() if line.strip()]
    result = compare(a.clean, a.corrupt, clips, condition=a.condition, parser_spec=a.parser)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
