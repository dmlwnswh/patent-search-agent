"""Validate actual batch-call budgets, complete candidate review, and literal evidence."""
from collections import Counter

from patent_search.single_reader.validation import citation_outcomes, invalid, strict_json
from patent_search.citation_reader.evidence import evidence_spans
from patent_search.reranker.tools import READ_CHARACTERS, read_parameters


def trace(events, records, corpus_hash, query, budget, config, candidates, candidate_hash):
    questions = [e for e in events if e.get('event') == 'question']
    if len(questions) != 1 or not events or events[0] is not questions[0]:
        raise ValueError('Require one isolated question')
    header = questions[0]['data']
    if (header.get('harness_version') != 'v05a' or header.get('query_id') != query['query_id']
            or header.get('prompt') != query['text'] or header.get('tool_budget') != budget
            or header.get('bm25') != config or header.get('candidate_sha256') != candidate_hash):
        raise ValueError('Question or configuration mismatch')
    allowed = {h['document_id'] for h in candidates['hits']}
    handle_map = {h['candidate_id']: h['document_id'] for h in candidates['hits']}
    admitted, completed, read_ids, reads, registry = {}, set(), set(), [], {}
    listed = False
    failures = 0
    reviewed_fields = {doc: set() for doc in allowed}
    for event in events[1:]:
        kind, data = event.get('event'), event.get('data', {})
        if kind not in ('tool_admitted', 'tool_result'):
            continue
        cid, name = data.get('toolCallId'), data.get('toolName')
        if kind == 'tool_admitted':
            if (name not in ('get_candidates', 'read_patents') or not isinstance(cid, str) or not cid
                    or cid in admitted or len(admitted) >= budget or type(data.get('ordinal')) is not int
                    or data['ordinal'] != len(admitted) + 1 or not isinstance(data.get('params'), dict)):
                raise ValueError('Invalid tool admission or budget exceeded')
            admitted[cid] = data
            continue
        if cid not in admitted or cid in completed or admitted[cid]['toolName'] != name:
            raise ValueError('Result without a matching unique admission')
        completed.add(cid)
        if data.get('isError') is True:
            failures += 1
            continue
        if data.get('isError') is not False:
            raise ValueError('Missing result success status')
        detail = data['result']['details']
        if (detail.get('corpus_sha256') != corpus_hash or detail.get('corpus_documents') != len(records)
                or detail.get('candidate_sha256') != candidate_hash):
            raise ValueError('Corpus/candidate snapshot changed')
        params = admitted[cid]['params']
        if name == 'get_candidates':
            if params or detail != {**candidates, 'candidate_sha256': candidate_hash}:
                raise ValueError('Candidates differ from frozen BM25 top ten')
            listed = True
            continue
        if not listed:
            raise ValueError('Read before successful candidate lookup')
        handles, fields, start = read_parameters(params, set(handle_map))
        ids = [handle_map[h] for h in handles]
        documents = detail['documents']
        if ([doc['document_id'] for doc in documents] != ids
                or [doc['candidate_id'] for doc in documents] != handles):
            raise ValueError('Batch documents differ from requested candidates')
        for document in documents:
            doc = document['document_id']; raw = records[doc]
            if document['title'] != raw.get('invention_title', ''):
                raise ValueError('Source title mismatch')
            if [r['field'] for r in document['reads']] != fields:
                raise ValueError('Missing or extra read field')
            for read in document['reads']:
                source = raw.get(read['field'], '')
                text = source[start:start + READ_CHARACTERS]
                next_start = start + len(text) if start + len(text) < len(source) else None
                if (read['document_id'] != doc or type(read['start']) is not int
                        or read['start'] != start or start > len(source) or read['text'] != text
                        or read['source_length'] != len(source) or read['next_start'] != next_start):
                    raise ValueError('Read range does not match the corpus')
                spans = evidence_spans(read, corpus_hash)
                if read.get('evidence_spans') != spans:
                    raise ValueError('Evidence span tampering')
                reads.append(read)
                reviewed_fields[doc].add(read['field'])
                for span in spans:
                    if span['span_id'] in registry and registry[span['span_id']] != span:
                        raise ValueError('Conflicting span ID')
                    registry[span['span_id']] = span
            read_ids.add(doc)
    if set(admitted) != completed or not listed or read_ids != allowed:
        raise ValueError('Incomplete candidate lookup or source review')
    if any(fields != {'abstract', 'claims'} for fields in reviewed_fields.values()):
        raise ValueError('Every candidate requires abstract and claims review')
    return reads, registry, len(admitted), failures


def validate(answer, events, records, corpus_hash, query, budget, config, candidates, candidate_hash):
    try:
        data = strict_json(answer)
    except (ValueError, TypeError) as exc:
        return invalid('invalid_output', str(exc))
    if (not isinstance(data, dict) or not isinstance(data.get('answer'), str)
            or not isinstance(data.get('citations'), list) or not isinstance(data.get('candidate_assessments'), list)):
        return invalid('invalid_output', 'Require answer, candidate_assessments, and citations')
    handle_map = {h['candidate_id']: h['document_id'] for h in candidates['hits']}
    selected_handles = data.get('ranked_candidate_ids')
    if (not isinstance(selected_handles, list) or len(selected_handles) > 5
            or any(not isinstance(h, str) or h not in handle_map for h in selected_handles)):
        return invalid('invalid_ranking', 'Select exact fixed candidate handles, never raw patent IDs')
    mapped_assessments = []
    for row in data['candidate_assessments']:
        if (not isinstance(row, dict) or set(row) != {'candidate_id', 'relevance', 'matched_conditions', 'missing_conditions'}
                or not isinstance(row['candidate_id'], str) or row['candidate_id'] not in handle_map):
            return invalid('invalid_output', 'Unknown or malformed candidate handle in assessment')
        mapped_assessments.append({'document_id': handle_map[row['candidate_id']],
                                  **{k: row[k] for k in ('relevance', 'matched_conditions', 'missing_conditions')}})
    data = {**data, 'candidate_assessments': mapped_assessments,
            'ranked_document_ids': [handle_map[h] for h in selected_handles]}
    allowed = {h['document_id'] for h in candidates['hits']}
    estimates = {}
    for row in data['candidate_assessments']:
        if (not isinstance(row, dict) or set(row) != {'document_id', 'relevance', 'matched_conditions', 'missing_conditions'}
                or not isinstance(row['document_id'], str) or row['document_id'] not in allowed
                or row['document_id'] in estimates or type(row['relevance']) is not int
                or row['relevance'] not in (0, 1, 2) or not isinstance(row['matched_conditions'], str)
                or not isinstance(row['missing_conditions'], str)):
            return invalid('invalid_output', 'Invalid or duplicate candidate assessment')
        estimates[row['document_id']] = row['relevance']
    if set(estimates) != allowed:
        return invalid('invalid_output', 'Every fixed candidate needs an assessment')
    ranked = data.get('ranked_document_ids')
    positive = {doc for doc, grade in estimates.items() if grade > 0}
    if (not isinstance(ranked, list) or len(ranked) > 5 or any(not isinstance(doc, str) for doc in ranked)
            or len(set(ranked)) != len(ranked) or any(doc not in positive for doc in ranked)
            ):
        return invalid('invalid_ranking', 'Require unique source candidates, at most five, without assessed grade zero')
    # Count and self-grade consistency are diagnostic policy issues, not evidence
    # forgery. Keep the model's actual ranking; P@5/DCG already penalize omissions.
    warnings = []
    if len(ranked) < min(5, len(positive)):
        warnings.append('assessed_related_candidates_omitted')
    if ([estimates[doc] for doc in ranked] != sorted((estimates[doc] for doc in ranked), reverse=True)
            or (ranked and any(estimates[doc] > min(estimates[d] for d in ranked) for doc in positive - set(ranked)))):
        warnings.append('self_assessment_order_inconsistent')
    try:
        reads, registry, used, failures = trace(events, records, corpus_hash, query, budget, config, candidates, candidate_hash)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return invalid('invalid_trace', str(exc))
    supported_docs = {s['document_id'] for s in registry.values()}
    if not positive <= supported_docs:
        return invalid('invalid_ranking', 'Positive assessment without nonempty source evidence')
    outcomes, resolved, seen = [], [], set()
    for i, citation in enumerate(data['citations']):
        if not isinstance(citation, dict) or set(citation) != {'span_id'} or not isinstance(citation.get('span_id'), str):
            outcomes.append({'index': i, 'status': 'invalid_schema'}); continue
        sid = citation['span_id']
        status = 'duplicate_span_reference' if sid in seen else 'unknown_span_in_this_question' if sid not in registry else 'valid'
        seen.add(sid)
        outcomes.append({'index': i, 'span_id': sid, 'status': status})
        if status == 'valid':
            resolved.append(registry[sid].copy())
    if citation_outcomes(resolved, records, reads)['status'] != 'pass':
        return invalid('invalid_trace', 'Resolved citation failed exact source verification')
    cited = {c['document_id'] for c in resolved}
    uncited = [doc for doc in ranked if doc not in cited]
    passed = all(r['status'] == 'valid' for r in outcomes) and not uncited
    canonical = {'answer': data['answer'], 'candidate_assessments': data['candidate_assessments'],
                 'ranked_candidate_ids': selected_handles,
                 'candidate_resolution_provenance': 'exact_frozen_candidate_handle_lookup',
                 'assessment_provenance': 'model_estimates_not_human_ground_truth',
                 'recommendation_policy_warnings': warnings,
                 'ranked_document_ids': ranked, 'citations': resolved,
                 'citation_resolution_status': 'pass' if passed else 'fail',
                 'uncited_ranked_document_ids': uncited,
                 'unresolved_citation_indices': [r['index'] for r in outcomes if r['status'] != 'valid']}
    return {'status': 'valid', 'ranked_document_ids': ranked, 'tool_calls_used': used,
            'tool_execution_errors': failures, 'candidate_count': len(allowed),
            'recommendation_policy_warnings': warnings,
            'omitted_assessed_related_candidates': sorted(positive - set(ranked)),
            'assessed_candidates': len(estimates), 'model_grade_counts': dict(Counter(estimates.values())),
            'citations': {'status': 'pass' if passed else 'fail', 'outcomes': outcomes,
                          'uncited_ranked_document_ids': uncited, 'requested': len(data['citations']), 'resolved': len(resolved)},
            'resolved_answer': canonical,
            'citation_contract': 'model_selects_read_span_id_harness_supplies_literal_quote_and_offset'}
