"""Citation selection regressions using synthetic questions and source text."""
import copy
import json
import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_single_reader import CONFIG, QUERY, RECORDS, events_for
from patent_search.single_reader.validation import validate as validate_single_reader
from patent_search.citation_reader.tools import dispatch
from patent_search.citation_reader.evidence import evidence_spans
from patent_search.citation_reader.validation import validate
from patent_search.citation_reader.runner import main
from patent_search.retrieval import sha256


def citation_events():
    events = events_for()
    events[0]['data']['harness_version'] = 'v04'
    for event in events:
        if event['event'] == 'tool_result' and event['data']['toolName'] == 'read_patent':
            details = event['data']['result']['details']
            details['evidence_spans'] = evidence_spans(details, 'hash')
    return events


def first_span(events, doc='a'):
    return next(event['data']['result']['details']['evidence_spans'][0]
                for event in events if event['event'] == 'tool_result'
                and event['data']['toolName'] == 'read_patent'
                and event['data']['result']['details']['document_id'] == doc)


def answer(citations, ranked=None):
    return json.dumps({'answer': 'synthetic', 'ranked_document_ids': ['a'] if ranked is None else ranked,
                       'citations': citations}, ensure_ascii=False)


class CitationReaderTests(unittest.TestCase):
    def check(self, text, events):
        return validate(text, events, RECORDS, 'hash', QUERY, 4, CONFIG)

    def test_span_selection_resolves_nonzero_unicode_offset_without_editing_raw_answer(self):
        events = citation_events()
        for event in events:
            if event['event'] == 'tool_admitted' and event['data']['toolCallId'] == '2':
                event['data']['params']['start'] = 2
            if event['event'] == 'tool_result' and event['data']['toolCallId'] == '2':
                read = event['data']['result']['details']
                read.update(start=2, text=RECORDS['a']['abstract'][2:])
                read['evidence_spans'] = evidence_spans(read, 'hash')
        span = first_span(events)
        raw = answer([{'span_id': span['span_id']}])
        original_events = copy.deepcopy(events)
        result = self.check(raw, events)
        self.assertEqual(result['status'], 'valid')
        self.assertEqual(result['citations']['status'], 'pass')
        self.assertEqual(result['resolved_answer']['citations'][0]['start'], 2)
        self.assertEqual(result['resolved_answer']['citations'][0]['quote'], '나다 evidence')
        self.assertEqual(json.loads(raw)['citations'], [{'span_id': span['span_id']}])
        self.assertEqual(events, original_events)

    def test_unknown_or_other_question_spans_are_not_silently_replaced(self):
        events = citation_events()
        for span_id in ['invented', evidence_spans({'document_id': 'a', 'field': 'abstract',
                         'start': 0, 'text': 'another source'}, 'hash')[0]['span_id']]:
            result = self.check(answer([{'span_id': span_id}]), events)
            self.assertEqual(result['citations']['status'], 'fail')
            self.assertEqual(result['citations']['outcomes'][0]['status'], 'unknown_span_in_this_question')
            self.assertEqual(result['resolved_answer']['citations'], [])
            self.assertEqual(result['resolved_answer']['citation_resolution_status'], 'fail')
        old_span_id = first_span(events)['span_id']
        result = self.check(answer([{'span_id': old_span_id}], ranked=[]), events[:1])
        self.assertEqual(result['citations']['status'], 'fail')

    def test_tampered_span_payload_and_wrong_corpus_trace_fail_closed(self):
        events = citation_events()
        first_span(events)['quote'] = 'forged'
        self.assertEqual(self.check(answer([]), events)['status'], 'invalid_trace')
        events = citation_events()
        events[2]['data']['result']['details']['corpus_sha256'] = 'other'
        self.assertEqual(self.check(answer([]), events)['status'], 'invalid_trace')

    def test_duplicate_extra_fields_and_missing_rank_coverage_remain_failures(self):
        events = citation_events(); span_id = first_span(events)['span_id']
        result = self.check(answer([{'span_id': span_id}, {'span_id': span_id}]), events)
        self.assertEqual(result['citations']['outcomes'][1]['status'], 'duplicate_span_reference')
        self.assertEqual(result['resolved_answer']['citation_resolution_status'], 'fail')
        result = self.check(answer([{'span_id': span_id, 'start': 999}]), events)
        self.assertEqual(result['citations']['outcomes'][0]['status'], 'invalid_schema')
        result = self.check(answer([]), events)
        self.assertEqual(result['citations']['status'], 'fail')
        self.assertEqual(result['citations']['uncited_ranked_document_ids'], ['a'])
        result = self.check(answer([], ranked=[]), events[:1])
        self.assertEqual(result['citations']['status'], 'pass')

    def test_previous_wrong_offsets_are_still_rejected_by_frozen_baseline(self):
        raw = json.dumps({'answer': 'x', 'ranked_document_ids': ['a'], 'citations': [
            {'document_id': 'a', 'field': 'abstract', 'start': 0, 'quote': '나다'}]})
        previous = validate_single_reader(raw, events_for(), RECORDS, 'hash', QUERY, 4, CONFIG)
        self.assertEqual(previous['citations']['status'], 'fail')
        result = self.check(raw, citation_events())
        self.assertEqual(result['citations']['outcomes'][0]['status'], 'invalid_schema')

    def test_read_bridge_preserves_full_text_and_pagination_with_literal_spans(self):
        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td) / 'corpus.jsonl'
            source = '가😀' + '반복 내용. ' * 400
            corpus.write_text(json.dumps({'document_id': 'a', 'raw': {'abstract': source}}) + '\n', encoding='utf-8')
            first = dispatch('read', {'document_id': 'a', 'start': 2}, corpus, CONFIG)
            second = dispatch('read', {'document_id': 'a', 'start': first['next_start']}, corpus, CONFIG)
            self.assertEqual(first['text'] + second['text'], source[2:])
            for read in (first, second):
                for span in read['evidence_spans']:
                    self.assertEqual(source[span['start']:span['start'] + len(span['quote'])], span['quote'])
                    self.assertTrue(read['start'] <= span['start'] < read['start'] + len(read['text']))

    def test_runner_preserves_raw_selection_and_writes_separate_resolved_citation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); corpus = root / 'corpus.jsonl'; queries = root / 'queries.jsonl'; out = root / 'run'
            corpus.write_text(''.join(json.dumps({'document_id': d, 'raw': r}) + '\n' for d, r in RECORDS.items()), encoding='utf-8')
            queries.write_text(json.dumps(QUERY) + '\n', encoding='utf-8')
            def fake_run(cmd, **kwargs):
                self.assertTrue(any(str(part).replace('\\', '/').endswith('citation_reader/extension.mjs') for part in cmd))
                events = citation_events(); digest = sha256(corpus)
                for e in events:
                    if e['event'] != 'tool_result':continue
                    detail = e['data']['result']['details'];detail['corpus_sha256'] = digest
                    if e['data']['toolName'] == 'read_patent':detail['evidence_spans'] = evidence_spans(detail, digest)
                span_id = first_span(events)['span_id']
                log = Path(kwargs['env']['PI_PATENT_LOG_DIR']) / 'synthetic.jsonl'
                log.write_text(''.join(json.dumps(e) + '\n' for e in events), encoding='utf-8')
                kwargs['stdout'].write(answer([{'span_id': span_id}]))
                return SimpleNamespace(returncode=0)
            with patch('patent_search.citation_reader.runner.subprocess.run', side_effect=fake_run):
                self.assertEqual(main(['--queries', str(queries), '--corpus', str(corpus), '--output', str(out),
                                       '--provider', 'synthetic', '--model', 'synthetic', '--pi', sys.executable,
                                       '--tool-budget', '4']), 0)
            raw = json.loads((out / f"{QUERY['query_id']}.answer.txt").read_text(encoding='utf-8'))
            resolved = json.loads((out / f"{QUERY['query_id']}.resolved.json").read_text(encoding='utf-8'))
            manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(set(raw['citations'][0]), {'span_id'})
            self.assertEqual(resolved['citations'][0]['quote'], RECORDS['a']['abstract'])
            self.assertEqual(resolved['citation_resolution_status'], 'pass')
            self.assertEqual(manifest['citation_validation_counts'], {'pass': 1})


if __name__ == '__main__':
    unittest.main()
