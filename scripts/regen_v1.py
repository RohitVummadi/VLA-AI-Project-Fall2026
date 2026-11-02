import csv, sys
sys.path.insert(0, ".")
from parsing.intent import parse_intent

src = "parsing/annotations_review.csv"
dst = "parsing/annotations_review_v1.csv"

rows = list(csv.DictReader(open(src, newline="")))
fields = rows[0].keys()

out = []
for r in rows:
    p = parse_intent(r["reasoning_text"])
    r2 = dict(r)
    r2["proposed_long"] = p["long"]
    r2["proposed_lat"] = p["lat"]
    r2["proposed_yield"] = str(p["yield"]).lower()
    r2["proposed_cause_entities"] = ";".join(p["cause_entities"])
    out.append(r2)

w = csv.DictWriter(open(dst, "w", newline=""), fieldnames=fields)
w.writeheader()
w.writerows(out)
print(f"wrote {dst} with {len(out)} rows")