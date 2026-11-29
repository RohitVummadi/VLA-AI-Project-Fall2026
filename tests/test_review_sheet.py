import csv
from pathlib import Path
import tempfile

import unittest

from scripts.review_sheet import write_preserving_reviews


def row(clip='a'):
    return dict(clip_id=clip, long='STOP', lat='KEEP', target_timestamp_us=5100000,
                figure='new.png', human_judgment='', reviewer='', notes='')


class ReviewSheetTests(unittest.TestCase):
    def test_rerender_preserves_reviews_by_clip_not_row_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'review.csv'
            saved=row(); saved.update(human_judgment='Lat: no', reviewer='Owen', notes='TURN_LEFT', review_date='2026-11-22')
            write_preserving_reviews(path,[saved,row('b')])
            write_preserving_reviews(path,[row('b'),row()])
            with path.open(newline='') as stream:
                result=list(csv.DictReader(stream))
            assert result[1]['human_judgment']=='Lat: no'
            assert result[1]['notes']=='TURN_LEFT'
            assert result[1]['review_date']=='2026-11-22'
            assert result[0]['human_judgment']==''


    def test_changed_labels_cannot_silently_reuse_judgments(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'review.csv'
            saved=row(); saved['human_judgment']='yes'
            write_preserving_reviews(path,[saved]); before=path.read_bytes()
            changed=row(); changed['lat']='TURN_LEFT'
            with self.assertRaisesRegex(ValueError, 'labels or timing changed'):
                write_preserving_reviews(path,[changed])
            assert path.read_bytes()==before


    def test_reviewed_cases_cannot_be_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'review.csv'
            saved=row(); saved['notes']='My judgment'
            write_preserving_reviews(path,[saved]); before=path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'Cannot remove'):
                write_preserving_reviews(path,[row('b')])
            assert path.read_bytes()==before
