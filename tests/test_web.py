"""Interactive batch reranking preserves verified evidence and does not hide model failures."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from patent_search.web import PatentSearchAgent
from patent_search.retrieval import sha256
from tests.test_reranker import RECORDS, answer_for, events_for


class PlaygroundTests(unittest.TestCase):
    def invoke(self, root, mode):
        corpus = root / 'corpus.jsonl'
        corpus.write_text(''.join(json.dumps(dict(document_id=d, raw=r)) + '\n' for d,r in RECORDS.items()), encoding='utf-8')
        engine = PatentSearchAgent(corpus, root / 'requests', pi=sys.executable)
        def fake_run(cmd, **kwargs):
            if mode == 'failure':
                return SimpleNamespace(returncode=1)
            candidate_path = Path(kwargs['env']['PATENT_CANDIDATES'])
            candidates = json.loads(candidate_path.read_text(encoding='utf-8'))
            qid = kwargs['env']['PI_PATENT_QUERY_ID']
            query = dict(query_id=qid, intent_id=qid, split='interactive', input_type='sentence', text=candidates['query'])
            events = events_for(candidates, sha256(candidate_path), query)
            answer = answer_for(events)
            if mode == 'bad_citation': answer['citations'][0]['span_id'] = 'unknown'
            (Path(kwargs['env']['PI_PATENT_LOG_DIR']) / 'events.jsonl').write_text(
                ''.join(json.dumps(e) + '\n' for e in events), encoding='utf-8')
            kwargs['stdout'].write(json.dumps(answer))
            return SimpleNamespace(returncode=0)
        with patch('patent_search.web.subprocess.run', side_effect=fake_run):
            result = engine.ask('evidence technical means')
        return engine, result

    def test_interactive_request_displays_exact_verified_quotes_and_is_archived_separately(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); engine, result = self.invoke(root, 'success')
            self.assertEqual(result['validation_status'], 'valid')
            self.assertEqual(result['citation_status'], 'pass')
            self.assertEqual(len(result['hits']), 5)
            for hit in result['hits']:
                quote = hit['excerpt']
                self.assertEqual(quote['text'], engine.raw[hit['document_id']][quote['field']][quote['start']:quote['start']+len(quote['text'])])
            manifest = json.loads(next((root/'requests').glob('*/manifest.json')).read_text())
            self.assertEqual(manifest['scope'], 'interactive_not_benchmark')
            self.assertEqual(manifest['config']['tool_budget'], 4)
            with self.assertRaises(ValueError): engine.ask(' ')
            with self.assertRaises(ValueError): engine.ask('x' * 2001)

    def test_failed_model_call_does_not_fall_back_to_uncertified_BM25_hits(self):
        with tempfile.TemporaryDirectory() as td:
            _, result = self.invoke(Path(td), 'failure')
            self.assertEqual(result['hits'], [])
            self.assertEqual(result['validation_status'], 'execution_failure')

    def test_missing_citation_is_visible_without_substituting_a_search_excerpt(self):
        with tempfile.TemporaryDirectory() as td:
            _, result = self.invoke(Path(td), 'bad_citation')
            self.assertEqual(result['citation_status'], 'fail')
            self.assertIn('검증', result['answer'])
            self.assertIn('검증되지', result['hits'][0]['excerpt']['text'])


if __name__ == '__main__':
    unittest.main()
