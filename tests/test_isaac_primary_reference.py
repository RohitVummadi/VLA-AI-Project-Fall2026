import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path('submission/week4/annotation/isaac_primary_reference')

class IsaacPrimaryReferenceTests(unittest.TestCase):
    def test_reproduces_primary_reference_scores_without_changing_labels(self):
        with (ROOT/'source/v3_annotation1.csv').open(encoding='utf-8-sig') as f:original=list(csv.DictReader(f))
        with (ROOT/'reference_annotations.csv').open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),150)
        self.assertEqual([(r['id'],r['reasoning_text'],r['long'],r['lat']) for r in rows],[(r['id'],r['reasoning_text'],r['long'],r['lat']) for r in original])
        spec=importlib.util.spec_from_file_location('reference_parser',ROOT/'source/intent_v3.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        counts={field:sum(module.parse_intent(r['reasoning_text'])[field]==r[field] for r in rows) for field in ['long','lat']}
        self.assertEqual(counts,{'long':129,'lat':142})
        record=json.loads((ROOT/'reference_score.json').read_text())
        self.assertFalse(record['formal_held_out_check_c_established'])
        self.assertIsNone(record['cohen_kappa'])
        self.assertEqual(record['parser_sha256'],hashlib.sha256((ROOT/'source/intent_v3.py').read_bytes()).hexdigest())

    def test_preserved_import_hashes_match(self):
        manifest=json.loads((ROOT/'IMPORT_MANIFEST.json').read_text())
        for name,record in manifest.items():
            self.assertNotIn('__pycache__',Path(name).parts)
            self.assertNotEqual(Path(name).suffix,'.pyc')
            data=(ROOT/name).read_bytes()
            self.assertEqual(len(data),record['bytes'])
            self.assertEqual(hashlib.sha256(data).hexdigest(),record['sha256'])
