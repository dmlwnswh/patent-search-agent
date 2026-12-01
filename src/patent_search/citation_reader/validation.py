"""Resolve explicit span selections; retain raw output and reject unknown selections."""
import copy
import json

from patent_search.single_reader.validation import invalid, strict_json, validate as validate_single_reader
from patent_search.citation_reader.evidence import evidence_spans


def validate(answer, events, records, corpus_hash, query, budget, config):
    try:
        data = strict_json(answer)
    except (ValueError, TypeError) as exc:
        return invalid('invalid_output', str(exc))
    if (not isinstance(data, dict) or not isinstance(data.get('answer'), str)
            or not isinstance(data.get('citations'), list)):
        return invalid('invalid_output', 'Require answer string and citations list')
    try:
        if (not events or events[0].get('event') != 'question'
                or events[0]['data'].get('harness_version') != 'v04'):
            raise ValueError('Expected an isolated citation-reader question log')
        # Reuse the original single-reader checks in memory. The citation-reader log on
        # disk is never rewritten and no model quote or offset is repaired.
        adapted = copy.deepcopy(events)
        adapted[0]['data']['harness_version'] = 'v03'
        canonical = {'answer': data['answer'], 'ranked_document_ids': data.get('ranked_document_ids'),
                     'citations': []}
        base = validate_single_reader(json.dumps(canonical, ensure_ascii=False), adapted, records,
                            corpus_hash, query, budget, config)
        if base['status'] != 'valid':
            return base
        registry = {}
        for event in events:
            value = event.get('data', {})
            if (event.get('event') != 'tool_result' or value.get('toolName') != 'read_patent'
                    or value.get('isError') is not False):
                continue
            read = value['result']['details']
            expected = evidence_spans(read, corpus_hash)
            if read.get('evidence_spans') != expected:
                raise ValueError('Read evidence spans do not match their literal source range')
            for span in expected:
                if span['span_id'] in registry and registry[span['span_id']] != span:
                    raise ValueError('Conflicting span identifier')
                registry[span['span_id']] = span
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return invalid('invalid_trace', str(exc))
    outcomes, resolved, seen = [], [], set()
    for i, citation in enumerate(data['citations']):
        if (not isinstance(citation, dict) or set(citation) != {'span_id'}
                or not isinstance(citation.get('span_id'), str)):
            outcomes.append({'index': i, 'status': 'invalid_schema'})
            continue
        span_id = citation['span_id']
        if span_id in seen:
            outcomes.append({'index': i, 'span_id': span_id, 'status': 'duplicate_span_reference'})
            continue
        seen.add(span_id)
        if span_id not in registry:
            outcomes.append({'index': i, 'span_id': span_id, 'status': 'unknown_span_in_this_question'})
            continue
        span = registry[span_id]
        resolved.append(span.copy())
        outcomes.append({'index': i, 'span_id': span_id, 'status': 'valid'})
    canonical['citations'] = resolved
    # Independently recheck the resolved quote/offset against the corpus and read
    # windows, using the same exact-match citation verifier as the baseline.
    checked = validate_single_reader(json.dumps(canonical, ensure_ascii=False), adapted, records,
                           corpus_hash, query, budget, config)
    if checked['status'] != 'valid':
        return checked
    if checked['citations']['status'] != 'pass':
        return invalid('invalid_trace', 'Resolved citation failed original verifier')
    cited_ids = {span['document_id'] for span in resolved}
    uncited = [doc for doc in base['ranked_document_ids'] if doc not in cited_ids]
    passed = all(row['status'] == 'valid' for row in outcomes) and not uncited
    canonical['citation_resolution_status'] = 'pass' if passed else 'fail'
    canonical['unresolved_citation_indices'] = [row['index'] for row in outcomes if row['status'] != 'valid']
    canonical['uncited_ranked_document_ids'] = uncited
    return {**base, 'citations': {'status': 'pass' if passed else 'fail', 'outcomes': outcomes,
             'uncited_ranked_document_ids': uncited, 'requested': len(data['citations']),
             'resolved': len(resolved)}, 'resolved_answer': canonical,
            'citation_contract': 'model_selects_read_span_id_harness_supplies_literal_quote_and_offset'}
