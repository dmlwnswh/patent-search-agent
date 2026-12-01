"""Missing labels and failed test questions cannot disappear from final scoring."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import patent_search.judgments as final
from patent_search.retrieval import sha256


class FinalJudgmentTests(unittest.TestCase):
    def test_unjudged_documents_block_scoring_without_becoming_zero(self):
        with patch.object(final, 'inputs', return_value=({}, [], {})), \
                patch.object(final, 'judgments', return_value=({}, [], ['J0001'])):
            self.assertEqual(final.score(), 2)

    def test_same_queries_with_different_serialization_and_failure_retention(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); run = root / 'run'; target = run / 'v05a_budget4'
            target.mkdir(parents=True)
            queries = [dict(query_id=f'T{i}_{kind}', intent_id=f'T{i}', split='test',
                input_type=kind, text='synthetic') for i in range(50) for kind in ('keywords', 'sentence')]
            source = root / 'queries.jsonl'
            source.write_text(''.join(json.dumps(q, separators=(',', ':')) + '\n' for q in queries))
            selected = target / 'selected_queries.jsonl'
            selected.write_text(''.join(json.dumps(q) + '\n' for q in queries))
            self.assertNotEqual(sha256(source), sha256(selected))
            corpus = root / 'corpus.jsonl'
            corpus.write_text('\n'.join(json.dumps(dict(document_id=d)) for d in ('d1', 'd2')))
            (run / 'frozen_config.json').write_text('{}')
            results = [dict(query_id=q['query_id'], query=q['text'], intent_id=q['intent_id'],
                input_type=q['input_type'], hits=[dict(rank=1, document_id='d1')]) for q in queries]
            baseline = dict(config={'top_k': 10}, queries_sha256=sha256(source), results=results)
            agent = json.loads(json.dumps(baseline)); agent['config']['top_k'] = 5
            agent['queries_sha256'] = sha256(selected)
            agent['results'][0].update(hits=[], validation_status='execution_failure')
            (target / 'results.json').write_text(json.dumps(agent))
            (target / 'manifest.json').write_text(json.dumps(dict(status='completed', runs=[{}] * 100,
                inputs_unchanged=True, runtime_sources_unchanged=True, frozen_protocol_unchanged=True,
                citation_validation_counts={'pass': 99, 'fail': 1})))
            rows = [dict(intent_id=f'T{i}', document_id=d, relevance=str(g), rationale='literal source',
                reviewer='synthetic') for i in range(50) for d, g in [('d1', 2), ('d2', 0)]]
            frozen = dict(paths={'corpus': 'corpus.jsonl'})
            with patch.object(final, 'ROOT', root), patch.object(final, 'RUN', run), \
                    patch.object(final, 'inputs', return_value=(frozen, queries, baseline)), \
                    patch.object(final, 'judgments', return_value=({'scope': 'synthetic'}, rows, [])):
                self.assertEqual(final.score(), 0)
            output = json.loads((run / 'evaluation/comparison.json').read_text())
            self.assertAlmostEqual(output['methods']['BM25']['pooled_groups']['overall']['precision@5'], .2)
            self.assertAlmostEqual(output['methods']['v05A']['pooled_groups']['overall']['precision@5'], .198)
            self.assertAlmostEqual(output['methods']['v05A']['pooled_groups']['overall']['recall@5'], .99)
            self.assertEqual(output['citation_validation_counts']['fail'], 1)


if __name__ == '__main__':
    unittest.main()
