import csv
import json
from pathlib import Path
import unittest

from scripts.compare_reviewers import compare_reviewers


class PairedReviewTests(unittest.TestCase):
    def test_reproduces_same_text_agreement_before_adjudication(self):
        base=Path('submission/week4/annotation')
        reference=base/'isaac_primary_reference/reference_annotations.csv'
        second=base/'isaac_rohit_comparison/rohit_annotations.csv'
        result=compare_reviewers(reference,reference,second)
        self.assertEqual(result['rows'],150)
        self.assertEqual(result['inter_annotator']['long']['agreed'],141)
        self.assertEqual(result['inter_annotator']['lat']['agreed'],149)
        self.assertAlmostEqual(result['inter_annotator']['long']['kappa'],2401/2626)
        self.assertAlmostEqual(result['inter_annotator']['lat']['kappa'],8111/8186)
        self.assertEqual(result['disagreeing_texts'],10)
        self.assertFalse(result['adjudication_performed'])
        recorded=json.loads(Path('submission/week4/report-inputs/isaac_rohit_interannotator.json').read_text())
        self.assertEqual(result['inter_annotator'],recorded['inter_annotator'])
        self.assertFalse(recorded['formal_held_out_check_c_established'])

    def test_every_submitted_label_name_and_date_is_present(self):
        p=Path('submission/week4/annotation/isaac_rohit_comparison/rohit_annotations.csv')
        with p.open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len({r['id'] for r in rows}),150)
        self.assertEqual({r['annotator_name'] for r in rows},{'Rohit'})
        self.assertEqual({r['annotation_date'] for r in rows},{'2026-11-11'})
        self.assertTrue(all(r['long'] and r['lat'] for r in rows))
