"""Synthetic proof of fixed candidates, five supported results, and batch-call accounting."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from patent_search.retrieval import sha256
from patent_search.reranker.candidates import snapshots
from patent_search.reranker.tools import MAX_BYTES, batch_read, read_parameters
from patent_search.reranker.runner import main
from patent_search.reranker.validation import validate

HANDLES = {f'C{i+1:02}': f'd{i}' for i in range(10)}

CONFIG = {'k1': 1.2, 'b': 0.75, 'tokenizer': 'mixed'}
QUERY = {'query_id': 'D_keywords', 'intent_id': 'D', 'input_type': 'keywords',
         'split': 'development', 'text': 'synthetic patent query'}
RECORDS = {f'd{i}': {'invention_title': f'title {i}', 'abstract': f'가😀 evidence {i}',
                      'claims': f'technical means {i}'} for i in range(10)}


def candidate_snapshot(query=QUERY, corpus_hash='hash'):
    return {'method': 'fixed_bm25_candidates', 'query_id': query['query_id'], 'query': query['text'],
            'corpus_sha256': corpus_hash, 'corpus_documents': len(RECORDS), 'bm25': CONFIG.copy(),
            'hits': [{'candidate_id': f'C{i+1:02}', 'rank': i + 1, 'document_id': doc, 'title': raw['invention_title'], 'score': 10 - i}
                     for i, (doc, raw) in enumerate(RECORDS.items())]}


def events_for(candidates=None, candidate_hash='snapshot', query=QUERY):
    candidates = candidates or candidate_snapshot(query)
    corpus_hash = candidates['corpus_sha256']
    events = [{'event': 'question', 'data': {'harness_version': 'v05a', 'query_id': query['query_id'],
              'prompt': query['text'], 'tool_budget': 4, 'bm25': CONFIG.copy(), 'candidate_sha256': candidate_hash}}]
    def tool(name, params, detail):
        ordinal = sum(e['event'] == 'tool_admitted' for e in events) + 1; cid = str(ordinal)
        events.append({'event': 'tool_admitted', 'data': {'toolName': name, 'toolCallId': cid, 'ordinal': ordinal, 'params': params}})
        events.append({'event': 'tool_result', 'data': {'toolName': name, 'toolCallId': cid, 'isError': False,
                       'result': {'details': copy.deepcopy(detail)}}})
    tool('get_candidates', {}, {**candidates, 'candidate_sha256': candidate_hash})
    ids = {h['candidate_id']: h['document_id'] for h in candidates['hits']}
    for subset in (list(ids)[:5], list(ids)[5:]):
        tool('read_patents', {'candidate_ids': subset}, {'corpus_sha256': corpus_hash,
             'corpus_documents': len(RECORDS), 'candidate_sha256': candidate_hash,
             'documents': batch_read(RECORDS, ids, {'candidate_ids': subset}, corpus_hash)})
    return events


def answer_for(events):
    spans = {}
    for event in events:
        if event['event'] != 'tool_result' or event['data']['toolName'] != 'read_patents': continue
        for doc in event['data']['result']['details']['documents']:
            spans[doc['document_id']] = doc['reads'][0]['evidence_spans'][0]['span_id']
    return {'answer': 'synthetic', 'candidate_assessments': [
        {'candidate_id': f'C{i+1:02}', 'relevance': 2 if i < 3 else 1 if i < 8 else 0,
         'matched_conditions': 'source match', 'missing_conditions': 'partial limitation' if i >= 3 else ''}
        for i, doc in enumerate(RECORDS)],
        'ranked_candidate_ids': list(HANDLES)[:5], 'citations': [{'span_id': spans[d]} for d in list(RECORDS)[:5]]}


class RerankerTests(unittest.TestCase):
    def check(self, data, events):
        return validate(json.dumps(data), events, RECORDS, 'hash', QUERY, 4, CONFIG, candidate_snapshot(), 'snapshot')

    def test_five_cited_recommendations_after_ten_reads_use_only_three_calls(self):
        events = events_for(); result = self.check(answer_for(events), events)
        self.assertEqual(result['status'], 'valid')
        self.assertEqual(result['tool_calls_used'], 3)
        self.assertEqual(result['assessed_candidates'], 10)
        self.assertEqual(len(result['ranked_document_ids']), 5)
        self.assertEqual(result['citations']['status'], 'pass')
        self.assertEqual(result['resolved_answer']['assessment_provenance'], 'model_estimates_not_human_ground_truth')

    def test_all_candidates_must_be_read_and_assessed(self):
        events = events_for(); data = answer_for(events)
        self.assertEqual(self.check(data, events[:-2])['status'], 'invalid_trace')
        data['candidate_assessments'].pop()
        self.assertEqual(self.check(data, events)['status'], 'invalid_output')

    def test_abstract_only_review_cannot_stand_in_for_all_source_fields(self):
        events = events_for();data = answer_for(events)
        for e in events:
            if e['event']=='tool_admitted' and e['data']['toolName']=='read_patents':
                e['data']['params']['fields']=['abstract']
            if e['event']=='tool_result' and e['data']['toolName']=='read_patents':
                for doc in e['data']['result']['details']['documents']:doc['reads']=doc['reads'][:1]
        self.assertEqual(self.check(data,events)['status'],'invalid_trace')

    def test_candidate_expansion_and_source_tampering_are_rejected(self):
        original = events_for(); data = answer_for(original)
        changed = copy.deepcopy(original)
        changed[2]['data']['result']['details']['hits'][0]['document_id'] = 'outside'
        self.assertEqual(self.check(data, changed)['status'], 'invalid_trace')
        changed = copy.deepcopy(original)
        changed[4]['data']['result']['details']['documents'][0]['reads'][0]['text'] = 'forged'
        self.assertEqual(self.check(data, changed)['status'], 'invalid_trace')

    def test_grade_zero_padding_is_rejected_but_short_real_rankings_are_preserved(self):
        events = events_for(); data = answer_for(events)
        changed = copy.deepcopy(data);changed['ranked_candidate_ids'] = ['C01','C02','C03','C04','C10']
        self.assertEqual(self.check(changed, events)['status'], 'invalid_ranking')
        for ranked,warning in [(['C01'],'assessed_related_candidates_omitted'),
                               (['C04','C01','C02','C03','C05'],'self_assessment_order_inconsistent')]:
            changed = copy.deepcopy(data);changed['ranked_candidate_ids'] = ranked
            result=self.check(changed, events)
            self.assertEqual(result['status'],'valid')
            self.assertEqual(result['ranked_document_ids'],[HANDLES[h] for h in ranked])
            self.assertIn(warning,result['recommendation_policy_warnings'])

    def test_bad_or_missing_citations_are_not_hidden_by_valid_ranking(self):
        events = events_for(); data = answer_for(events);data['citations'][0]['span_id'] = 'unknown'
        result = self.check(data, events)
        self.assertEqual(result['status'], 'valid')
        self.assertEqual(result['citations']['status'], 'fail')
        self.assertEqual(result['citations']['uncited_ranked_document_ids'], ['d0'])

    def test_unknown_handles_and_raw_patent_id_substitution_are_not_repaired(self):
        events=events_for();data=answer_for(events)
        data['ranked_candidate_ids']=['C99']
        self.assertEqual(self.check(data,events)['status'],'invalid_ranking')
        data=answer_for(events);data['ranked_document_ids']=['d0'];data.pop('ranked_candidate_ids')
        self.assertEqual(self.check(data,events)['status'],'invalid_ranking')
        result=self.check(answer_for(events),events)
        self.assertEqual(result['ranked_document_ids'],list(RECORDS)[:5])
        self.assertEqual(result['resolved_answer']['candidate_resolution_provenance'],'exact_frozen_candidate_handle_lookup')

    def test_batches_are_bounded_and_offsets_remain_literal(self):
        for params in [{'candidate_ids': list(HANDLES)[:6]}, {'candidate_ids': ['C01', 'C01']},
                       {'candidate_ids': ['outside']}, {'candidate_ids': ['C01'], 'start': True}]:
            with self.assertRaises(ValueError): read_parameters(params, set(HANDLES))
        raw = {doc: {'invention_title': doc, 'abstract': '😀' * 1000, 'claims': '😀' * 1000} for doc in list(RECORDS)[:5]}
        selected = {h:d for h,d in HANDLES.items() if d in raw}
        documents = batch_read(raw, selected, {'candidate_ids': list(selected), 'start': 2}, 'hash')
        self.assertLess(len(json.dumps({'documents': documents}, ensure_ascii=False).encode('utf-8')), MAX_BYTES)
        for document in documents:
            for read in document['reads']:
                for span in read['evidence_spans']:
                    self.assertEqual(raw[span['document_id']][span['field']][span['start']:span['start'] + len(span['quote'])], span['quote'])

    def test_snapshot_strips_extra_labels_and_rejects_configuration_changes(self):
        cache = candidate_snapshot();hits = copy.deepcopy(cache['hits']);hits[0]['human_grade'] = 2
        run = {'method': 'bm25', 'corpus_sha256': 'hash', 'config': {**CONFIG, 'top_k': 10},
               'results': [{'query_id': QUERY['query_id'], 'query': QUERY['text'], 'intent_id': QUERY['intent_id'], 'hits': hits}]}
        result = snapshots(run, [QUERY], [QUERY], RECORDS, 'hash', CONFIG)
        self.assertNotIn('human_grade', str(result))
        run['config']['k1'] = 0.6
        with self.assertRaises(ValueError): snapshots(run, [QUERY], [QUERY], RECORDS, 'hash', CONFIG)

    def test_runner_uses_sanitized_snapshot_and_resolves_batch_citations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td);corpus = root/'corpus.jsonl';queries = root/'queries.jsonl';cache = root/'bm25.json';out = root/'run'
            corpus.write_text(''.join(json.dumps({'document_id': d, 'raw': r})+'\n' for d,r in RECORDS.items()), encoding='utf-8')
            queries.write_text(json.dumps(QUERY)+'\n', encoding='utf-8')
            snap = candidate_snapshot(corpus_hash=sha256(corpus))
            cache.write_text(json.dumps({'method':'bm25','corpus_sha256':sha256(corpus),'queries_sha256':sha256(queries),
                             'config':{**CONFIG,'top_k':10},'results':[{'query_id':QUERY['query_id'],'query':QUERY['text'],
                             'intent_id':QUERY['intent_id'],'hits':snap['hits']}]}),encoding='utf-8')
            def fake_run(cmd, **kwargs):
                candidate_path=Path(kwargs['env']['PATENT_CANDIDATES']);candidates=json.loads(candidate_path.read_text(encoding='utf-8'))
                events=events_for(candidates,sha256(candidate_path));log=Path(kwargs['env']['PI_PATENT_LOG_DIR'])/'events.jsonl'
                log.write_text(''.join(json.dumps(e)+'\n' for e in events),encoding='utf-8')
                kwargs['stdout'].write(json.dumps(answer_for(events)))
                return SimpleNamespace(returncode=0)
            with patch('patent_search.reranker.runner.subprocess.run',side_effect=fake_run):
                result=main(['--queries',str(queries),'--candidate-queries',str(queries),'--candidates',str(cache),
                             '--corpus',str(corpus),'--output',str(out),'--provider','synthetic','--model','synthetic',
                             '--pi',sys.executable,'--tool-budget','4'])
            self.assertEqual(result,0)
            manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
            validation=json.loads((out/(QUERY['query_id']+'.validation.json')).read_text(encoding='utf-8'))
            self.assertEqual(manifest['candidate_mode'],'fixed_BM25_top10_no_query_expansion')
            self.assertEqual(validation['tool_calls_used'],3)
            self.assertEqual(manifest['citation_validation_counts'],{'pass':1})


if __name__ == '__main__':
    unittest.main()
