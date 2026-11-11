import csv
import hashlib
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
import zipfile

ROOT=Path('submission/week4')
REVIEW=ROOT/'student-d/adeniyi-review'


class StudentDReviewTests(unittest.TestCase):
    def test_repaired_judgments_and_reasons_match_supplied_document(self):
        with zipfile.ZipFile(REVIEW/'Adeniyi_30_Example_Review.docx') as archive:
            tree=ET.fromstring(archive.read('word/document.xml'))
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        table=tree.findall('.//w:tbl',ns)[1]
        source=[[''.join(t.text or '' for t in cell.findall('.//w:t',ns)) for cell in row.findall('./w:tc',ns)] for row in table.findall('./w:tr',ns)][1:]
        with (REVIEW/'reviewer2_repaired.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),30)
        self.assertEqual(len({r['clip_id'] for r in rows}),30)
        for row,original in zip(rows,source):
            self.assertEqual([row['clip_id'][:8],row['long_correct'],row['lat_correct'],row['notes']],
                             [original[1],original[3],original[4],original[5]])
            self.assertEqual(row['reviewer_name'],'Adeniyi')
            self.assertIn('AI reading',row['review_basis'])

    def test_comparison_distinguishes_uncertainty_from_disagreement(self):
        data=json.loads((REVIEW/'comparison_summary.json').read_text())
        self.assertEqual((data['clear_no_judgments'],data['uncertain_judgments'],data['matching_yes_judgments']),(9,16,35))
        self.assertEqual(data['both_dimensions_yes_clips'],10)
        self.assertEqual(data['threshold_status'],'proposals_only_no_joint_decision')
        for name,digest in data['source_hashes'].items():
            self.assertEqual(hashlib.sha256((REVIEW/name).read_bytes()).hexdigest(),digest)
        self.assertEqual(data['original_zip_hash_mismatches'],['reviewer2.csv'])

    def test_saved_diagnostics_cover_original_labels_without_changes(self):
        with (REVIEW/'all_clip_diagnostics.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        with Path('submission/week4/student-d/threshold-revision/before/configs/gt_intents.csv').open() as stream:
            original={r['clip_id']:(r['long'],r['lat']) for r in csv.DictReader(stream)}
        self.assertEqual({r['clip_id']:(r['long'],r['lat']) for r in rows},original)
        summary=json.loads((REVIEW/'diagnostics_summary.json').read_text())
        self.assertEqual(summary['status'],'DESCRIPTIVE_DIAGNOSTICS_NO_RULE_CHANGE')
        groups=summary['cohorts']
        self.assertEqual(groups['all_exported']['clips'],1300)
        for key,value in groups['all_exported'].items():
            self.assertEqual(value,groups['dev'][key]+groups['test'][key])
        for key,expected in [('nudge_peak_below_1m',162),('maintain_with_net_speed_drop_at_least_2mps',108),('accelerate_below_proposed_relative_cutoff',45)]:
            self.assertEqual(groups['all_exported'][key],expected)
        with (ROOT/'report-inputs/calibration/threshold_decisions.csv').open() as stream:
            rows=list(csv.DictReader(stream))
            self.assertEqual(next(r['final_value'] for r in rows if r['parameter']=='nudge_peak_min_m'),'0.5')
            self.assertTrue(all(r['reviewer1_name']=='Owen' and r['reviewer2_name']=='Adeniyi Onaolapo' and r['decision_date']=='2026-11-11' for r in rows))
