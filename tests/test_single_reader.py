"""Synthetic checks: no human test queries, LLM, or network calls."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from patent_search.retrieval import BM25, sha256
from patent_search.single_reader.tools import dispatch
from patent_search.single_reader.runner import development_queries, main
from patent_search.single_reader.validation import validate

CONFIG = {'k1': 1.2, 'b': 0.75, 'tokenizer': 'mixed'}
QUERY = {'query_id': 'synthetic_sentence', 'intent_id': 'synthetic', 'input_type': 'sentence',
         'split': 'development', 'text': 'synthetic query'}
RECORDS = {'a': {'abstract': '가😀나다 evidence'}, 'b': {'abstract': 'second evidence'}}


def events_for(query=QUERY, records=RECORDS, corpus_hash='hash', budget=4, config=CONFIG):
    events = [{'event': 'question', 'data': {'harness_version': 'v03', 'query_id': query['query_id'],
              'prompt': query['text'], 'tool_budget': budget, 'bm25': config}}]
    def tool(name, params, details):
        ordinal = sum(e['event'] == 'tool_admitted' for e in events) + 1
        call_id = str(ordinal)
        events.append({'event': 'tool_admitted', 'data': {'toolName': name, 'toolCallId': call_id,
                       'ordinal': ordinal, 'params': params}})
        events.append({'event': 'tool_result', 'data': {'toolName': name, 'toolCallId': call_id,
                       'isError': False, 'result': {'details': {**details, 'corpus_sha256': corpus_hash,
                       'corpus_documents': len(records)}}}})
    tool('search_patents', {'query': query['text']}, {'query': query['text'], 'config': config,
         'hits': [{'document_id': doc} for doc in records]})
    for doc, raw in records.items():
        tool('read_patent', {'document_id': doc}, {'document_id': doc, 'field': 'abstract',
             'start': 0, 'text': raw['abstract']})
    return events


def answer(ranked=None, citations=None):
    return json.dumps({'answer': 'synthetic', 'ranked_document_ids': ['b', 'a'] if ranked is None else ranked,
                       'citations': [] if citations is None else citations}, ensure_ascii=False)


class SingleReaderTests(unittest.TestCase):
    def check(self, text, events=None):
        return validate(text, events_for() if events is None else events, RECORDS, 'hash', QUERY, 4, CONFIG)

    def test_final_model_order_and_empty_ranking_are_preserved(self):
        self.assertEqual(self.check(answer())['ranked_document_ids'], ['b', 'a'])
        self.assertEqual(self.check(answer([]), events_for()[:1])['status'], 'valid')

    def test_malformed_outputs_never_become_partial_rankings(self):
        for text in ['```json\n{}\n```', '[]', '{"answer":"a","answer":"b"}',
                     answer(['a', 'a']), answer(['unknown']), answer(['a'] * 11), answer([False]),
                     json.dumps({'answer': 'x', 'citations': []})]:
            with self.subTest(text=text):
                result = self.check(text)
                self.assertNotEqual(result['status'], 'valid')
                self.assertEqual(result['ranked_document_ids'], [])

    def test_unread_unsearched_cross_question_and_wrong_corpus_are_rejected(self):
        no_b_read = events_for()[:-2]
        self.assertEqual(self.check(answer(), no_b_read)['status'], 'invalid_ranking')
        no_b_search = events_for()
        no_b_search[2]['data']['result']['details']['hits'] = [{'document_id': 'a'}]
        self.assertEqual(self.check(answer(), no_b_search)['status'], 'invalid_ranking')
        other_question = events_for()
        other_question[0]['data']['query_id'] = 'other'
        self.assertEqual(self.check(answer(), other_question)['status'], 'invalid_trace')
        self.assertEqual(self.check(answer(), events_for() + events_for())['status'], 'invalid_trace')
        wrong_corpus = events_for()
        wrong_corpus[2]['data']['result']['details']['corpus_sha256'] = 'different'
        self.assertEqual(self.check(answer(), wrong_corpus)['status'], 'invalid_trace')

    def test_citation_offsets_use_unicode_and_do_not_define_ranking_relevance(self):
        citation = {'document_id': 'a', 'field': 'abstract', 'start': 2, 'quote': '나다'}
        self.assertEqual(self.check(answer(citations=[citation]))['citations']['status'], 'pass')
        citation['start'] = 3
        result = self.check(answer(citations=[citation]))
        self.assertEqual(result['status'], 'valid')
        self.assertEqual(result['ranked_document_ids'], ['b', 'a'])
        self.assertEqual(result['citations']['status'], 'fail')

    def test_excess_budget_and_failed_reads_cannot_support_ranking(self):
        events = events_for()
        for ordinal in (4, 5):
            events.append({'event': 'tool_admitted', 'data': {'toolName': 'read_patent',
                           'toolCallId': str(ordinal), 'ordinal': ordinal, 'params': {'document_id': 'a'}}})
            events.append({'event': 'tool_result', 'data': {'toolName': 'read_patent',
                           'toolCallId': str(ordinal), 'isError': True}})
        self.assertEqual(self.check(answer(), events)['status'], 'invalid_trace')
        failed = events_for()
        failed[-1]['data']['isError'] = True
        self.assertEqual(self.check(answer(), failed)['status'], 'invalid_ranking')

    def test_bridge_propagates_bm25_configuration_and_read_offsets(self):
        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td) / 'corpus.jsonl'
            records = [{'document_id': doc, 'raw': raw} for doc, raw in RECORDS.items()]
            corpus.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
            config = {'k1': 0.6, 'b': 0.2, 'tokenizer': 'word'}
            result = dispatch('patent_search.retrieval', {'query': 'evidence'}, corpus, config)
            self.assertEqual(result['config'], config)
            self.assertEqual(result['hits'], BM25(records, **config).search('evidence', 5))
            read = dispatch('read', {'document_id': 'a', 'start': 2}, corpus, config)
            self.assertEqual(read['text'], RECORDS['a']['abstract'][2:])
            self.assertEqual(read['corpus_sha256'], sha256(corpus))

    def test_runner_retains_failed_query_as_empty_ranking_and_passes_budget(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            corpus, qfile, output = folder / 'corpus.jsonl', folder / 'queries.jsonl', folder / 'run'
            corpus.write_text(''.join(json.dumps({'document_id': d, 'raw': r}) + '\n'
                                      for d, r in RECORDS.items()), encoding='utf-8')
            second = {**QUERY, 'query_id': 'synthetic_keywords', 'input_type': 'keywords'}
            qfile.write_text(json.dumps(QUERY) + '\n' + json.dumps(second) + '\n', encoding='utf-8')
            def fake_run(cmd, **kwargs):
                env = kwargs['env']
                self.assertEqual(env['PATENT_TOOL_BUDGET'], '4')
                self.assertEqual(env['PATENT_BM25_K1'], '1.2')
                self.assertEqual(kwargs['stdin'], -3)  # subprocess.DEVNULL
                query = QUERY if env['PI_PATENT_QUERY_ID'] == QUERY['query_id'] else second
                log = Path(env['PI_PATENT_LOG_DIR']) / 'isolated.jsonl'
                log.write_text(''.join(json.dumps(e) + '\n' for e in
                               events_for(query=query, corpus_hash=sha256(corpus))), encoding='utf-8')
                kwargs['stdout'].write(answer() if query is QUERY else 'invalid JSON')
                return SimpleNamespace(returncode=0)
            with patch('patent_search.single_reader.runner.subprocess.run', side_effect=fake_run):
                code = main(['--queries', str(qfile), '--corpus', str(corpus), '--output', str(output),
                             '--provider', 'synthetic', '--model', 'synthetic', '--pi', sys.executable,
                             '--tool-budget', '4'])
            self.assertEqual(code, 1)
            run = json.loads((output / 'results.json').read_text(encoding='utf-8'))
            manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(len(run['results']), 2)
            self.assertEqual([h['document_id'] for h in run['results'][0]['hits']], ['b', 'a'])
            self.assertEqual(run['results'][1]['hits'], [])
            self.assertEqual(manifest['failed_queries'], 1)
            self.assertEqual(manifest['failure_rate'], 0.5)
            self.assertEqual(run['queries_sha256'], sha256(output / 'selected_queries.jsonl'))
            self.assertEqual(manifest['selected_queries_sha256'], run['queries_sha256'])

    def test_development_loader_refuses_mixed_and_unsafe_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'queries.jsonl'
            for queries in [[{**QUERY, 'split': 'test'}], [QUERY, QUERY],
                            [{**QUERY, 'query_id': '../escape'}], [QUERY, {**QUERY, 'split': 'test'}]]:
                path.write_text(''.join(json.dumps(q) + '\n' for q in queries), encoding='utf-8')
                with self.assertRaises(ValueError):
                    development_queries(path)


if __name__ == '__main__':
    unittest.main()
