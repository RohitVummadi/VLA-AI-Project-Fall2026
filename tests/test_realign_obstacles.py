import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from scripts.realign_obstacles import rebuild


class RealignmentTests(unittest.TestCase):
    def test_only_obstacle_fields_change_original_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'original.jsonl';out=Path(directory)/'fixed'
            original=dict(clip_id='clip',dataset_revision='pinned',t0_us=5100000,
                          trajectory=[[1,2,3]],lat='KEEP',long='STOP',
                          obstacle_status='old',obstacle_boxes_by_time=['old'])
            source.write_text(json.dumps(original)+'\n');before=source.read_bytes()
            avdi=SimpleNamespace(revision='pinned',features=SimpleNamespace(LABELS=SimpleNamespace(EGOMOTION='motion')),
                                 get_clip_feature=lambda *args,**kwargs:[])
            result=rebuild(source,out,avdi)
            self.assertEqual(result['status'],'complete')
            row=json.loads((out/'ground_truth.jsonl').read_text())
            self.assertEqual(row['trajectory'],original['trajectory'])
            self.assertEqual(row['obstacle_status'],'unavailable')
            self.assertNotIn('obstacle_boxes_by_time',row)
            self.assertEqual(source.read_bytes(),before)
