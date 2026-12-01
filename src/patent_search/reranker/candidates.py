"""Sanitize frozen lexical candidates without exposing human relevance judgments."""
import math


def snapshots(run, source_queries, selected_queries, records, corpus_hash, config):
    if run.get('method') != 'bm25' or run['corpus_sha256'] != corpus_hash:
        raise ValueError('Require BM25 candidates from the fixed corpus')
    if run['config']['top_k'] != 10 or any(run['config'][k] != v for k, v in config.items()):
        raise ValueError('Candidate depth/configuration mismatch')
    source = {q['query_id']: q for q in source_queries}
    results = {r['query_id']: r for r in run['results']}
    if len(source) != len(source_queries) or len(results) != len(run['results']) or set(source) != set(results):
        raise ValueError('Duplicate or missing candidate query')
    output = {}
    for query in selected_queries:
        qid = query['query_id']
        if qid not in source or any(query[k] != source[qid][k] for k in ('text', 'intent_id', 'input_type', 'split')):
            raise ValueError('Selected query differs from candidate source')
        result = results[qid]
        if result['query'] != query['text'] or result['intent_id'] != query['intent_id']:
            raise ValueError('Candidate query identity mismatch')
        hits, seen = [], set()
        if len(result['hits']) > 10:
            raise ValueError('More than ten candidates')
        for rank, hit in enumerate(result['hits'], 1):
            doc, score = hit['document_id'], hit['score']
            if (doc in seen or doc not in records or hit['rank'] != rank
                    or type(score) not in (int, float) or not math.isfinite(score)
                    or hit['title'] != records[doc].get('invention_title', '')):
                raise ValueError('Invalid fixed candidate')
            seen.add(doc)
            hits.append({'candidate_id': f'C{rank:02}', 'rank': rank, 'document_id': doc, 'title': hit['title'], 'score': score})
        output[qid] = {'method': 'fixed_bm25_candidates', 'query_id': qid, 'query': query['text'],
                       'corpus_sha256': corpus_hash, 'corpus_documents': len(records),
                       'bm25': config.copy(), 'hits': hits}
    return output
