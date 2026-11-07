from collections import Counter
import unittest
from scripts.build_annotation_batch import choose, normalize, screen


class AnnotationBatchTests(unittest.TestCase):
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
