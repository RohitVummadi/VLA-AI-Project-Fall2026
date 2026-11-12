"""Compare human annotation against parser v3 output."""
import csv
from collections import Counter

ANN = "parsing/v3_annotation1.csv"
PROP = "parsing/annotations_150_proposed.csv"

ann = {r["id"]: r for r in csv.DictReader(open(ANN, newline="", encoding="utf-8-sig"))}
prop = {r["id"]: r for r in csv.DictReader(open(PROP, newline="", encoding="utf-8-sig"))}

n = len(ann)
long_ok = sum(1 for i, r in ann.items() if r["long"].strip() == prop[i]["proposed_long"].strip())
lat_ok = sum(1 for i, r in ann.items() if r["lat"].strip() == prop[i]["proposed_lat"].strip())

print(f"=== Accuracy ===")
print(f"long: {long_ok}/{n} = {100*long_ok/n:.1f}%")
print(f"lat:  {lat_ok}/{n} = {100*lat_ok/n:.1f}%")
print()
print(f"Check (c) threshold is 85% — long {'PASS' if 100*long_ok/n >= 85 else 'FAIL'}, "
      f"lat {'PASS' if 100*lat_ok/n >= 85 else 'FAIL'}")
print()

LONG = ["STOP", "DECELERATE", "MAINTAIN", "ACCELERATE", "UNSPECIFIED", "UNKNOWN"]
LAT = ["KEEP", "LANE_CHANGE_LEFT", "LANE_CHANGE_RIGHT", "TURN_LEFT", "TURN_RIGHT",
       "NUDGE_LEFT", "NUDGE_RIGHT", "UNSPECIFIED", "UNKNOWN"]


def print_confusion(labels, ann_col, prop_col, title):
    print(f"=== Confusion matrix: {title} (rows=human, cols=parser) ===")
    cm = Counter()
    for i, r in ann.items():
        cm[(r[ann_col].strip(), prop[i][prop_col].strip())] += 1
    print(f"{'':18}" + "\t".join(f"{l[:8]:>10}" for l in labels))
    for true in labels:
        row = f"{true:18}"
        for pred in labels:
            row += f"{cm[(true, pred)]:>10}\t"
        print(row)
    print()


print_confusion(LONG, "long", "proposed_long", "long")
print_confusion(LAT, "lat", "proposed_lat", "lat")

print("=== Long disagreements ===")
for i, r in ann.items():
    h, p = r["long"].strip(), prop[i]["proposed_long"].strip()
    if h != p:
        print(f"{i}: human={h:12s} parser={p:12s} | {r['reasoning_text'][:70]}")

print()
print("=== Lat disagreements ===")
for i, r in ann.items():
    h, p = r["lat"].strip(), prop[i]["proposed_lat"].strip()
    if h != p:
        print(f"{i}: human={h:20s} parser={p:20s} | {r['reasoning_text'][:70]}")
