"""Validate final ranking separately from citation correctness; never repair model output."""
import json

FIELDS = {'invention_title', 'abstract', 'claims'}


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f'Nonfinite JSON value: {value}')

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def invalid(status, error):
    return {'status': status, 'error': error, 'ranked_document_ids': [],
            'citations': {'status': 'not_evaluated', 'outcomes': []}}


def trace(events, records, corpus_hash, query, budget, config):
    """Only accept this isolated question's admitted, completed tool executions."""
    questions = [e for e in events if e.get('event') == 'question']
    if len(questions) != 1 or not events or events[0] is not questions[0]:
        raise ValueError('Require exactly one question at the start of the log')
    question = questions[0]['data']
    if (question.get('harness_version') != 'v03' or question.get('query_id') != query['query_id']
            or question.get('prompt') != query['text'] or question.get('tool_budget') != budget
            or question.get('bm25') != config):
        raise ValueError('Question identity or experimental configuration mismatch')
    admitted, completed, searched, reads = {}, set(), set(), []
    for event in events[1:]:
        kind, data = event.get('event'), event.get('data', {})
        if kind not in ('tool_admitted', 'tool_result'):
            continue
        call_id, name = data.get('toolCallId'), data.get('toolName')
        if kind == 'tool_admitted':
            if (name not in ('search_patents', 'read_patent') or not isinstance(call_id, str)
                    or not call_id or call_id in admitted or len(admitted) >= budget
                    or type(data.get('ordinal')) is not int or data['ordinal'] != len(admitted) + 1
                    or not isinstance(data.get('params'), dict)):
                raise ValueError('Invalid admission or tool budget exceeded')
            admitted[call_id] = data
            continue
        if call_id not in admitted or call_id in completed or admitted[call_id]['toolName'] != name:
            raise ValueError('Tool result without a unique matching admission')
        completed.add(call_id)
        if data.get('isError') is True:
            continue
        if data.get('isError') is not False:
            raise ValueError('Missing tool success/error status')
        details = data.get('result', {}).get('details')
        if (not isinstance(details, dict) or details.get('corpus_sha256') != corpus_hash
                or details.get('corpus_documents') != len(records)):
            raise ValueError('Tool result corpus differs from the fixed experiment corpus')
        params = admitted[call_id]['params']
        if name == 'search_patents':
            hits = details.get('hits')
            depth = params.get('top_k', 5)
            if (details.get('config') != config or details.get('query') != params.get('query')
                    or type(depth) is not int or not 1 <= depth <= 10
                    or not isinstance(hits, list) or len(hits) > depth):
                raise ValueError('Invalid search result or BM25 configuration mismatch')
            ids = [h.get('document_id') if isinstance(h, dict) else None for h in hits]
            if any(not isinstance(doc, str) or doc not in records for doc in ids) or len(set(ids)) != len(ids):
                raise ValueError('Invalid document IDs in search results')
            searched.update(ids)
        else:
            doc, field, start, text = (details.get(k) for k in ('document_id', 'field', 'start', 'text'))
            if (not isinstance(doc, str) or doc not in records or field not in FIELDS
                    or type(start) is not int or start < 0 or not isinstance(text, str)
                    or doc != params.get('document_id') or field != params.get('field', 'abstract')
                    or start != params.get('start', 0)):
                raise ValueError('Invalid read range')
            source = records[doc].get(field, '')
            if (start > len(source) or source[start:start + len(text)] != text
                    or start + len(text) > len(source)):
                raise ValueError('Read range does not match the corpus original')
            if text:
                reads.append(details)
    if set(admitted) != completed:
        raise ValueError('Incomplete execution log')
    return searched, reads, len(admitted)


def citation_outcomes(citations, records, reads):
    outcomes = []
    for i, citation in enumerate(citations):
        status = 'valid'
        if not isinstance(citation, dict):
            status = 'invalid_schema'
        else:
            doc, field, start, quote = (citation.get(k) for k in ('document_id', 'field', 'start', 'quote'))
            if (not isinstance(doc, str) or not isinstance(field, str) or field not in FIELDS
                    or type(start) is not int or start < 0 or not isinstance(quote, str) or not quote):
                status = 'invalid_schema'
            elif doc not in records:
                status = 'unknown_document'
            elif records[doc].get(field, '')[start:start + len(quote)] != quote:
                status = 'offset_or_quote_mismatch'
            elif not any(r['document_id'] == doc and r['field'] == field
                         and r['start'] <= start and start + len(quote) <= r['start'] + len(r['text'])
                         for r in reads):
                status = 'not_read_in_this_question'
        outcomes.append({'index': i, 'status': status})
    return {'status': 'pass' if all(o['status'] == 'valid' for o in outcomes) else 'fail',
            'outcomes': outcomes}


def validate(answer, events, records, corpus_hash, query, budget, config):
    try:
        data = strict_json(answer)
    except (ValueError, TypeError) as exc:
        return invalid('invalid_output', str(exc))
    if (not isinstance(data, dict) or not isinstance(data.get('answer'), str)
            or not isinstance(data.get('citations'), list)):
        return invalid('invalid_output', 'Require answer string and citations list')
    ranked = data.get('ranked_document_ids')
    if (not isinstance(ranked, list) or len(ranked) > 10
            or any(not isinstance(doc, str) or not doc for doc in ranked)):
        return invalid('invalid_ranking', 'Require 0..10 document ID strings')
    if len(set(ranked)) != len(ranked) or any(doc not in records for doc in ranked):
        return invalid('invalid_ranking', 'Duplicate or corpus-external document ID')
    try:
        searched, reads, used = trace(events, records, corpus_hash, query, budget, config)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return invalid('invalid_trace', str(exc))
    read_ids = {r['document_id'] for r in reads}
    if any(doc not in searched or doc not in read_ids for doc in ranked):
        return invalid('invalid_ranking', 'Ranked document was not both searched and read in this question')
    return {'status': 'valid', 'ranked_document_ids': ranked, 'tool_calls_used': used,
            'citations': citation_outcomes(data['citations'], records, reads)}
