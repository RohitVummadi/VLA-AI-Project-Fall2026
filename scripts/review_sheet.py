"""Refresh generated case metadata without discarding manual review fields."""
import csv
from pathlib import Path


def write_preserving_reviews(path, rows):
    path = Path(path)
    fields = list(rows[0])
    if len({row['clip_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate generated clip IDs')
    if path.exists():
        with path.open(newline='', encoding='utf-8') as stream:
            reader = csv.DictReader(stream)
            old_fields = reader.fieldnames
            previous = list(reader)
        if len({row['clip_id'] for row in previous}) != len(previous):
            raise ValueError('Duplicate review clip IDs')
        generated_fields = set(fields) - {'human_judgment', 'reviewer', 'notes'}
        manual_fields = [name for name in old_fields if name not in generated_fields]
        fields.extend(name for name in old_fields if name not in fields)
        old = {row['clip_id']: row for row in previous}
        current = {row['clip_id'] for row in rows}
        for row in previous:
            if row['clip_id'] not in current and any(row.get(name) for name in manual_fields):
                raise ValueError('Cannot remove a case with saved review judgments')
        for row in rows:
            saved = old.get(row['clip_id'])
            if saved is None:
                continue
            reviewed = any(saved.get(name) for name in manual_fields)
            if reviewed and any(str(row.get(name, '')) != saved.get(name, '')
                                for name in ('long', 'lat', 'target_timestamp_us')):
                raise ValueError('Reviewed case labels or timing changed; preserve the old sheet and review separately')
            for name in manual_fields:
                row[name] = saved.get(name, '')
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
