"""Apply parser v3 to a batch CSV and write proposed_* columns.

Usage:
    python -m scripts.run_parser_on_batch --input path/to/batch.csv --output path/to/proposed.csv
"""

import argparse
import csv
import sys

from parsing.intent_v3 import parse_intent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with 'reasoning_text' column")
    ap.add_argument("--output", required=True, help="Output CSV path")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.input, newline="", encoding="utf-8-sig")))
    if not rows:
        print("empty input", file=sys.stderr)
        sys.exit(1)
    if "reasoning_text" not in rows[0]:
        print("input CSV missing 'reasoning_text' column", file=sys.stderr)
        sys.exit(1)

    fields = list(rows[0].keys())
    for new_field in ("proposed_long", "proposed_lat", "proposed_yield", "proposed_cause_entities"):
        if new_field not in fields:
            fields.append(new_field)

    for r in rows:
        try:
            out = parse_intent(r["reasoning_text"])
        except ValueError:
            out = {"long": "UNKNOWN", "lat": "UNKNOWN", "yield": False, "cause_entities": []}
        r["proposed_long"] = out["long"]
        r["proposed_lat"] = out["lat"]
        r["proposed_yield"] = str(out["yield"]).lower()
        r["proposed_cause_entities"] = ";".join(out["cause_entities"])

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {args.output} with {len(rows)} rows")


if __name__ == "__main__":
    main()