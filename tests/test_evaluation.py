import copy
import math
import unittest

from patent_search.evaluation import assess


class TopKTests(unittest.TestCase):
    def setUp(self):
        self.queries = [{'query_id': 'D_words', 'intent_id': 'D', 'split': 'development',
                         'input_type': 'keywords', 'text': 'query'},
                        {'query_id': 'D_sentence', 'intent_id': 'D', 'split': 'development',
                         'input_type': 'sentence', 'text': 'sentence'}]
        self.run = {'config': {'top_k': 10}, 'results': [
            {'query_id': q['query_id'], 'intent_id': q['intent_id'], 'input_type': q['input_type'],
             'query': q['text'], 'hits': [{'document_id': 'a'}, {'document_id': 'b'}]}
            for q in self.queries]}
        self.ids = {'a', 'b', 'c', 'unjudged_elsewhere'}
        self.grades = {('D', 'a'): 2, ('D', 'b'): 0}

    def test_short_result_uses_fixed_denominator_and_no_global_metrics(self):
        result = assess(self.run, self.queries, self.grades, self.ids)
        self.assertEqual(result['groups']['overall']['precision@5'], 0.2)
        self.assertEqual(result['groups']['overall']['dcg@5'], 3)
        self.assertIsNone(result['global_recall'])
        self.assertIsNone(result['global_ndcg'])

    def test_missing_topk_never_becomes_nonrelevant_or_partial_average(self):
        result = assess(self.run, self.queries, {('D', 'a'): 2}, self.ids)
        self.assertFalse(result['metrics_computed'])
        self.assertEqual(result['missing_pairs'], [['D', 'b']])
        self.assertNotIn('groups', result)

    def test_unjudged_below_cutoff_is_not_used(self):
        result = assess(self.run, self.queries, {('D', 'a'): 2}, self.ids, k=1)
        self.assertEqual(result['groups']['overall']['precision@1'], 1)

    def test_failed_question_is_retained_as_zero_not_dropped(self):
        self.run['results'][1].update(hits=[], validation_status='invalid_output')
        result = assess(self.run, self.queries, self.grades, self.ids)
        self.assertEqual(result['queries'], 2)
        self.assertEqual(result['groups']['overall']['precision@5'], 0.1)
        self.assertEqual(result['groups']['sentence']['precision@5'], 0)

    def test_graded_gain_and_position(self):
        result = assess(self.run, self.queries, {('D', 'a'): 1, ('D', 'b'): 2}, self.ids)
        self.assertAlmostEqual(result['groups']['overall']['dcg@5'], 1 + 3 / math.log2(3))

    def test_duplicate_missing_external_and_identity_errors_are_refused(self):
        cases = []
        duplicate = copy.deepcopy(self.run);duplicate['results'][0]['hits'].append({'document_id': 'a'});cases.append(duplicate)
        missing = copy.deepcopy(self.run);missing['results'].pop();cases.append(missing)
        external = copy.deepcopy(self.run);external['results'][0]['hits'] = [{'document_id': 'unknown'}];cases.append(external)
        wrong = copy.deepcopy(self.run);wrong['results'][0]['query'] = 'different';cases.append(wrong)
        for run in cases:
            with self.assertRaises(ValueError):
                assess(run, self.queries, self.grades, self.ids)


if __name__ == '__main__':
    unittest.main()
