"""Probe the pinned Student D README without changing its implementation."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/week3/evidence/student_d/README.md"
EXPECTED_SHA = "ca0b605245244df6728d7c670d6a0a14554a7bc27f34c3d74561dc07a5269d41"


def main():
    source = SOURCE.read_bytes()
    assert hashlib.sha256(source).hexdigest() == EXPECTED_SHA
    tree = ast.parse(source.decode())
    # Only load imports and definitions; skip the README's top-level demo.
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    namespace = {}
    exec(compile(tree, str(SOURCE), "exec"), namespace)
    extract = namespace["extract_traj_intent"]
    t = np.arange(1, 65) * 0.1
    s = np.arange(64) / 63
    outputs = {"stationary": extract(np.zeros((64, 2)), 0.0)}
    for name, sign in (("left_lane_change", 1), ("right_lane_change", -1)):
        trajectory = np.column_stack((10 * t, sign * 3.5 * (3 * s**2 - 2 * s**3)))
        outputs[name] = extract(trajectory, 10.0)
    assert outputs["stationary"]["longitudinal_intent"] == "MAINTAIN"
    assert outputs["stationary"]["lateral_intent"] == "KEEP"
    for name in ("left_lane_change", "right_lane_change"):
        assert outputs[name]["lateral_intent"] == "LANE_CHANGE"
    required = {"long", "lat", "yield", "cause_entities"}
    assert set(outputs["stationary"]) == {"longitudinal_intent", "lateral_intent", "diagnostics"}
    assert not required.issubset(outputs["stationary"])
    result = {
        "scope": "new synthetic coordinator probes, not Student D historical execution or data labels",
        "source_commit": "5c90e492e15a06958f9c33b59c08c717c71cf3df",
        "source_url": "https://github.com/AdeniyiOnaolapo/Trajectory-intent-extractor/blob/5c90e492e15a06958f9c33b59c08c717c71cf3df/README.md",
        "source_sha256": EXPECTED_SHA,
        "probe_script_commit": None,
        "probe_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "outputs": outputs,
    }
    output = ROOT / "artifacts/week3/evidence/student_d_contract_check.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
