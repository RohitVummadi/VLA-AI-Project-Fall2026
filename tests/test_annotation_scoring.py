"""Synthetic scoring checks, not a human annotation or parser accuracy result."""

import csv
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_annotations import cohen_kappa, score_annotations


class AnnotationScoringTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.batch = self.root / 'batch.csv'
        self.a = self.root / 'a.csv'
        self.b = self.root / 'b.csv'
        self.final = self.root / 'final.csv'
        self.original = [{'id': f'R{i + 1:03}',
                          'reasoning_text': f'{"Stop at red light" if i % 2 == 0 else "Keep lane"} {i}'}
                         for i in range(150)]
        self.write(self.batch, self.original)
        self.a_rows = [{**row, 'long': 'STOP' if i % 2 == 0 else 'MAINTAIN',
                        'lat': 'UNSPECIFIED' if i % 2 == 0 else 'KEEP',
                        'annotator_name': 'Synthetic A', 'annotation_date': '2026-11-06'}
                       for i, row in enumerate(self.original)]
        self.b_rows = [{**row, 'annotator_name': 'Synthetic B'} for row in self.a_rows]
        self.final_rows = [{key: value for key, value in row.items()
                            if key not in ('annotator_name', 'annotation_date')}
                           | {'adjudicator_name': 'Synthetic adjudicator', 'adjudication_date': '2026-11-07'}
                           for row in self.a_rows]
        self.write(self.a, self.a_rows)
        self.write(self.b, self.b_rows)
        self.write(self.final, self.final_rows)
        self.module = '_annotation_scoring_test_parser'
        self.parser_source = self.root / f'{self.module}.py'
        self.parser_source.write_text(
            'def parse(text):\n'
            '    return {"long": "STOP" if text.startswith("Stop") else "MAINTAIN",\n'
            '            "lat": "UNSPECIFIED" if text.startswith("Stop") else "KEEP"}\n')
        self.sha = hashlib.sha256(self.parser_source.read_bytes()).hexdigest()
        sys.path.insert(0, str(self.root))
        importlib.invalidate_caches()

    def tearDown(self):
        sys.modules.pop(self.module, None)
        sys.path.remove(str(self.root))
        self.temporary.cleanup()

    def write(self, path, rows):
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def score(self, sha=None):
        return score_annotations(self.batch, self.a, self.b, self.final,
                                 f'{self.module}:parse', self.sha if sha is None else sha)

    def test_known_kappa_and_degenerate_class(self):
        result = cohen_kappa(['A', 'A', 'B', 'B'], ['A', 'B', 'B', 'B'])
        self.assertEqual(result['kappa'], .5)
        self.assertEqual(result['observed_agreement'], .75)
        self.assertIsNone(cohen_kappa(['A', 'A'], ['A', 'A'])['kappa'])

    def test_separate_kappa_accuracy_errors_and_input_hashes(self):
        for row in self.b_rows[:10]:
            row['long'] = 'DECELERATE'
        self.write(self.b, self.b_rows)
        self.final_rows[0]['long'] = 'DECELERATE'
        self.write(self.final, self.final_rows)
        result = self.score()
        self.assertAlmostEqual(result['inter_annotator']['long']['kappa'], .875)
        self.assertEqual(result['inter_annotator']['lat']['kappa'], 1)
        self.assertEqual(len(result['inter_annotator']['long']['disagreement_ids']), 10)
        self.assertEqual(result['parser_accuracy']['long']['correct'], 149)
        self.assertEqual(result['parser_accuracy']['long']['common_error_pairs'],
                         [{'human': 'DECELERATE', 'parser': 'STOP', 'count': 1}])
        self.assertEqual(result['parser_accuracy']['long']['confusion_matrix']['DECELERATE']['STOP'], 1)
        self.assertEqual(result['input_sha256']['annotator_a'], hashlib.sha256(self.a.read_bytes()).hexdigest())
        self.assertEqual(result['parser_sha256'], self.sha)

    def test_rows_match_by_id_without_reordering_requirements(self):
        self.write(self.b, list(reversed(self.b_rows)))
        self.write(self.final, list(reversed(self.final_rows)))
        self.assertEqual(self.score()['parser_accuracy']['lat']['accuracy'], 1)

    def test_rejects_missing_labels_names_and_invalid_dates(self):
        for field, value in [('long', ''), ('lat', 'NUDGE'), ('annotator_name', ''),
                             ('annotation_date', ''), ('annotation_date', '2026-02-30')]:
            with self.subTest(field=field, value=value):
                changed = [dict(row) for row in self.a_rows]
                changed[0][field] = value
                self.write(self.a, changed)
                with self.assertRaises(ValueError):
                    self.score()
        self.write(self.a, self.a_rows)
        self.final_rows[0]['adjudication_date'] = ''
        self.write(self.final, self.final_rows)
        with self.assertRaisesRegex(ValueError, 'adjudication_date'):
            self.score()

    def test_rejects_altered_text_ids_and_incomplete_batch(self):
        for mutation in ('text', 'duplicate_id', 'missing_id', 'wrong_id'):
            with self.subTest(mutation=mutation):
                rows = [dict(row) for row in self.b_rows]
                if mutation == 'text':
                    rows[0]['reasoning_text'] += ' changed'
                elif mutation == 'duplicate_id':
                    rows[0]['id'] = rows[1]['id']
                elif mutation == 'missing_id':
                    rows.pop()
                else:
                    rows[0]['id'] = 'R999'
                self.write(self.b, rows)
                with self.assertRaises(ValueError):
                    self.score()

    def test_rejects_same_reviewer_and_suggested_labels(self):
        rows = [{**row, 'annotator_name': ' synthetic a '} for row in self.b_rows]
        self.write(self.b, rows)
        with self.assertRaisesRegex(ValueError, 'different human'):
            self.score()
        self.write(self.b, self.b_rows)
        self.write(self.a, [{**row, 'proposed_long': row['long']} for row in self.a_rows])
        with self.assertRaisesRegex(ValueError, 'model suggestions'):
            self.score()

    def test_rejects_missing_or_changed_parser_freeze_hash(self):
        for sha in ('', 'not-a-hash', '0' * 64):
            with self.subTest(sha=sha), self.assertRaises(ValueError):
                self.score(sha)
        self.parser_source.write_text(self.parser_source.read_text() + '\n# changed after freeze\n')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            self.score()


if __name__ == '__main__':
    unittest.main()
