import json
import tempfile
import unittest
from pathlib import Path

from patent_search.baseline import PatentEngine


class BaselineTests(unittest.TestCase):
    def test_bm25_preview_preserves_literal_evidence_without_label_access(self):
        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td) / 'corpus.jsonl'
            raw = {'invention_title': '태양전지 기술', 'abstract': '태양전지 박막 원문'}
            corpus.write_text(json.dumps(dict(document_id='a', raw=raw,
                                             labels=[{'keyword': 'secret'}])) + '\n', encoding='utf-8')
            for method in ('bm25_word', 'bm25_mixed'):
                engine = PatentEngine(corpus, method=method)
                answer = engine.ask('태양전지')
                self.assertEqual(answer['method'], method)
                self.assertEqual(answer['hits'][0]['document_id'], 'a')
                for citation in answer['citations']:
                    field, start = citation['source_field'], citation['start']
                    self.assertEqual(raw[field][start:start+len(citation['quote'])], citation['quote'])
                self.assertEqual(engine.ask('secret')['hits'], [])
                for question in (None, '', 'x' * 2001):
                    with self.assertRaises(ValueError):
                        engine.ask(question)


if __name__ == '__main__':
    unittest.main()
