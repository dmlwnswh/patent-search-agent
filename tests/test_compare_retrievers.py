import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from patent_search import compare_retrievers as comparison
from patent_search.retrieval import sha256


class BM25SelectionTests(unittest.TestCase):
    def fixture(self, root):
        corpus = root / 'corpus.jsonl'
        corpus.write_text(''.join(json.dumps(dict(document_id=doc, raw={'abstract': text}))+'\n'
                                 for doc, text in [('a', 'solar cell'), ('b', 'battery')]), encoding='utf-8')
        benchmark = root / 'benchmark'
        benchmark.mkdir()
        for split, intent, text in [('dev', 'D', 'solar'), ('test', 'T', 'battery')]:
            q = dict(query_id=intent, intent_id=intent, split='development' if split=='dev' else 'test',
                     input_type='keywords', text=text)
            (benchmark / (split+'_queries.jsonl')).write_text(json.dumps(q)+'\n', encoding='utf-8')
        qrels = benchmark / 'silver_qrels.csv'
        qrels.write_text('intent_id,document_id,relevance\nD,a,2\nD,b,0\nT,a,0\nT,b,2\n', encoding='utf-8')
        manifest = dict(corpus_sha256=sha256(corpus),
                        hashes={p.name: sha256(p) for p in benchmark.iterdir()})
        (benchmark / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        return corpus, benchmark

    def test_all_18_settings_and_development_freeze_before_test(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus, benchmark = self.fixture(root)
            output = root / 'output'
            original_read = comparison.read_queries
            def read(path):
                if path.name == 'test_queries.jsonl':
                    frozen = json.loads((output / 'selection_frozen_before_test.json').read_text())
                    self.assertFalse(frozen['test_tuning'])
                    self.assertEqual(set(frozen['methods']), {'bm25_word', 'bm25_mixed'})
                return original_read(path)
            with patch.object(comparison, 'read_queries', side_effect=read), contextlib.redirect_stdout(io.StringIO()):
                comparison.run(corpus, benchmark, output)
            with (output / 'summary_silver.csv').open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            dev = [r for r in rows if r['split']=='development']
            self.assertEqual(len(dev), 18)
            self.assertEqual(len([r for r in rows if r['split']=='test']), 2)
            settings = {(r['method'], json.loads(r['config'])['k1'], json.loads(r['config'])['b']) for r in dev}
            self.assertEqual(settings, {(m,k,b) for m in ('bm25_word','bm25_mixed')
                                       for k in (.6,1.2,1.8) for b in (.25,.75,1.0)})

    def test_changed_benchmark_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus, benchmark = self.fixture(root)
            with (benchmark / 'dev_queries.jsonl').open('a', encoding='utf-8') as f:
                f.write(' \n')
            with self.assertRaisesRegex(ValueError, 'Benchmark changed'):
                comparison.run(corpus, benchmark, root / 'output')


if __name__ == '__main__':
    unittest.main()
