import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from eval.confidence import load_failure_threshold, risk_coverage


class OwenIntegrationTests(unittest.TestCase):
    def test_frozen_threshold_and_saved_baseline(self):
        threshold = load_failure_threshold()
        self.assertEqual(threshold, 2.95)
        result = risk_coverage([1, 1], [2.95, 2.950001], [2.95, 2.950001], threshold)
        self.assertEqual(result['baseline_failure_rate'], .5)
        rows = json.loads(Path('submission/week4/report-inputs/model1_k1_baseline_summary.json').read_text())['per_clip']
        self.assertEqual(len(rows), 300)
        self.assertEqual(sum(r['metrics']['ade_6.4s'] > threshold for r in rows), 60)
        self.assertEqual([r['metrics']['ade_6.4s'] > threshold for r in rows],
                         [r['metrics']['ade_6.4s'] > 2.947481819330422 for r in rows])

    def test_threshold_refuses_unfrozen_or_wrong_comparison(self):
        config = json.loads(Path('configs/failure_threshold.json').read_text())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'threshold.json'
            for key, value in [('status', 'proposal'), ('comparison', 'greater_or_equal'), ('threshold_m', float('nan'))]:
                path.write_text(json.dumps({**config, key:value}))
                with self.assertRaises(ValueError):load_failure_threshold(path)

    def test_owen_evidence_hashes_and_comparison_coverage(self):
        root=Path('submission/week4/student-b/student_b_final')
        imported=root.parent
        manifest=json.loads((imported/'IMPORT_MANIFEST.json').read_text())
        for name, record in manifest.items():
            data=(imported/name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),record['sha256'],name)
            self.assertEqual(len(data),record['bytes'],name)
        summaries=json.loads((root/'all_summaries.json').read_text())
        self.assertEqual([r['matched_dev_clips'] for r in summaries],[300,299,299,296,286,254,239])
        with Path('configs/splits/dev.csv').open() as stream:
            dev={r['clip_id'] for r in csv.DictReader(stream)}
        for item in summaries:
            with (root/item['configuration']/'per_clip.csv').open() as stream:
                ids={r['clip_id'] for r in csv.DictReader(stream)}
            self.assertEqual(len(ids),item['matched_dev_clips'])
            self.assertTrue(ids <= dev)
            self.assertEqual(ids | set(item['excluded_clip_ids']),dev)

    def test_review_preserves_one_completed_and_one_blank_sheet(self):
        path=Path('submission/week4/human-review/Student_D_Review_Package.zip')
        with zipfile.ZipFile(path) as archive:
            prefix='Student_D_Review_Package/'
            hashes=json.loads(archive.read(prefix+'file_hashes.json'))
            for name, expected in hashes.items():
                self.assertEqual(hashlib.sha256(archive.read(prefix+name)).hexdigest(),expected)
            first=list(csv.DictReader(io.StringIO(archive.read(prefix+'reviewer1.csv').decode())))
            second=list(csv.DictReader(io.StringIO(archive.read(prefix+'reviewer2.csv').decode())))
        self.assertEqual(len(first),30)
        self.assertEqual({r['clip_id'] for r in first},{r['clip_id'] for r in second})
        for row in first:
            self.assertEqual((row['long_correct'],row['lat_correct'],row['reviewer_name'],row['review_date']),
                             ('yes','yes','Owen','2026-11-10'))
        for row in second:
            self.assertTrue(all(not row[c] for c in ('long_correct','lat_correct','reviewer_name','review_date')))

    def test_refreshed_curves_keep_saved_selection_errors(self):
        inputs=Path('submission/week4/report-inputs')
        current=json.loads(Path('submission/week4/student-d/threshold-revision/before/submission/week4/report-inputs/selection_model1_k16_t06.json').read_text())
        old=json.loads((inputs.parent/'archive/before_Owen_selection_model1_k16_t06.json').read_text())
        self.assertEqual(current['per_clip'],old['per_clip'])
        self.assertEqual(current['confidence']['failure_threshold_m'],2.95)
        self.assertEqual(current['confidence']['baseline_failure_rate'],.2)
