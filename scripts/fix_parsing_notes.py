import csv

path = "parsing/annotations_review_v1.csv"
rows = []
with open(path, newline="", encoding="utf-8-sig") as f:
    reader = csv.reader(f)
    header = next(reader)
    n = len(header)
    for row in reader:
        if len(row) > n:
            note = "; ".join(p.strip() for p in row[n - 1:] if p.strip())
            row = row[:n - 1] + [note]
        rows.append(row)

with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)
print(f"fixed {len(rows)} rows")