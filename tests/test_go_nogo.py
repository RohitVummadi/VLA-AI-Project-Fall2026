import unittest
from eval.go_nogo import summarize


def configs():
    rows=[]
    for temp in (.6,.8,1.):
        config=dict(model='nvidia/Alpamayo-1.5-10B',temperature=temp)
        curve=dict(k=16,strata=dict(all=dict(methods=dict(oracle_best_of_k={'ade_6.4s':.5 if temp==.8 else 1}),
              oracle_relative_improvement_over_default_95ci=dict(relative_improvement=.3,ci_lower=.2,ci_upper=.4))))
        rows.append((dict(candidate_configuration=config,candidate_k=16,clips=300,curves=[curve]),
                     dict(configuration=config,k=16,clips=300,parser_source_sha256='frozen',
                          fraction_clips_with_two_or_more_parsed_intents=.2)))
    return rows


class GoNoGoTests(unittest.TestCase):
    def test_no_go_claim_without_humans_or_full_sweep(self):
        self.assertEqual(summarize(configs()[:2])['status'],'INCOMPLETE_SWEEP')
        result=summarize(configs())
        self.assertEqual(result['status'],'AWAITING_HUMAN_VALIDATION')
        self.assertEqual(result['best_temperature'],.8)
        self.assertIsNone(result['check_c']['passed'])

    def test_accuracy_thresholds_and_hash(self):
        annotation=dict(rows=150,parser_sha256='frozen',parser_accuracy={f:dict(accuracy=.85) for f in ['long','lat']})
        self.assertEqual(summarize(configs(),annotation)['status'],'GO_CRITERIA_MET')
        annotation['parser_accuracy']['lat']['accuracy']=.84
        self.assertEqual(summarize(configs(),annotation)['status'],'PARSER_ACCURACY_BELOW_THRESHOLD')
        annotation['parser_sha256']='changed'
        with self.assertRaises(ValueError):summarize(configs(),annotation)

    def test_changed_revision_cannot_choose_a_better_temperature(self):
        rows=configs();rows[1][0]['candidate_configuration']['dataset_revision']='different'
        with self.assertRaisesRegex(ValueError,'revisions'):summarize(rows)
