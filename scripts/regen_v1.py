"""Refresh parser suggestions while preserving every supplied reviewed field."""
import csv
from pathlib import Path

from parsing.intent_v2 import parse_intent

ROOT = Path(__file__).resolve().parents[1]


def regenerate(source, destination):
    with Path(source).open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if not rows:
        raise ValueError("The review sheet is empty")
    for row in rows:
        prediction = parse_intent(row["reasoning_text"])
        for key, value in prediction.items():
            row["proposed_" + key] = (";".join(value) if isinstance(value, list)
                                      else str(value).lower() if isinstance(value, bool) else value)
    with Path(destination).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = regenerate(ROOT / "parsing/annotations_review_v1.csv",
                      ROOT / "parsing/annotations_review_v2.csv")
    print(f"Refreshed {len(rows)} suggestions; supplied review labels preserved")
