from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from scripts.build_annotation_batch import choose, normalize, screen, annotation_source


class AnnotationBatchTests(unittest.TestCase):
    def test_accounted_failures_allow_only_complete_pairs_as_annotation_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'samples.jsonl';ids=[f'clip{i}' for i in range(300)]
            pin=Path('configs/dataset_revision.txt').read_text().strip()
            rows=[dict(clip_id=clip,sample_id=0,model='fixture',temperature=.8,seed=42,
                       reasoning_text='Keep lane',trajectory=[[0,0,0]]*64,log_prob=None,runtime_s=1.,perturbation=None,
                       dataset_revision=pin,model_revision_resolved='modelrev') for clip in ids[:10]]
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            run=dict(status='failed',clip_ids=ids,settings=dict(k=1),requested_clips=300,successful_clips=10,
                     failures=290,dataset_revision=pin,model_revision_resolved='modelrev')
            path.with_suffix('.run.json').write_text(json.dumps(run))
            errors=[dict(clip_id=c,error_type='ValueError') for c in ids[10:]]
            path.with_suffix('.errors.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in errors))
            path.with_suffix('.metrics.jsonl').write_text(''.join(json.dumps(dict(clip_id=c,k=1,seed=42,inference_s=1.))+'\n' for c in ids[:10]))
            saved,record=annotation_source(path,set(ids));self.assertEqual(len(saved),10)
            self.assertEqual(record['status'],'failed')
            path.with_suffix('.errors.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in errors[1:]))
            with self.assertRaisesRegex(ValueError,'error evidence'):annotation_source(path,set(ids))

    def test_model_specific_language_shortage_is_disclosed_not_fabricated(self):
        rows=[r for r in self.rows() if not(r['model']=='one' and screen(r['reasoning_text'])=='nudge')]
        selected=choose(rows,set())
        self.assertEqual(len(selected),150)
        self.assertEqual(Counter(r['model'] for r in selected),{'one':75,'two':75})
        self.assertTrue(any(screen(r['reasoning_text'])=='nudge' for r in selected))
    def rows(self):
        return [dict(model=model,clip_id=f'clip{i}',sample_id=i,
                     reasoning_text=f'{phrase} for observation {i} model {model}')
                for model in ['one','two'] for phrase in ['nudge left','change lanes','turn left','stop','slow down']
                for i in range(20)]

    def test_blind_diverse_unique_and_repeatable(self):
        rows=self.rows();excluded={normalize(rows[0]['reasoning_text'])}
        selected=choose(rows,excluded)
        self.assertEqual(selected,choose(list(reversed(rows)),excluded))
        self.assertEqual(len(selected),150)
        self.assertEqual(Counter(r['model'] for r in selected),{'one':75,'two':75})
        self.assertEqual(len({normalize(r['reasoning_text']) for r in selected}),150)
        self.assertTrue(excluded.isdisjoint(normalize(r['reasoning_text']) for r in selected))
        for model in ['one','two']:
            counts=Counter(screen(r['reasoning_text']) for r in selected if r['model']==model)
            self.assertTrue(all(counts[k]>=5 for k in ['nudge','lane_change','turn','stop','decelerate']))

    def test_missing_language_or_second_model_fails(self):
        rows=self.rows()
        for subset in [[r for r in rows if r['model']=='one'],
                       [r for r in rows if screen(r['reasoning_text'])!='nudge']]:
            with self.assertRaises(ValueError):choose(subset,set())
