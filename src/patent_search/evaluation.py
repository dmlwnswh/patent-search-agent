"""P@K/DCG@K with complete returned top-K judgments; never infer global Recall/nDCG."""
import argparse
import csv
import json
import math
from pathlib import Path

from patent_search.retrieval import sha256


def load_judgments(path, intents, document_ids):
    judgments = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['intent_id'] not in intents:
                continue
            key = (row['intent_id'], row['document_id'])
            if key in judgments or key[1] not in document_ids or row['relevance'] not in ('0', '1', '2'):
                raise ValueError('Duplicate, unknown, or unjudged relevance row')
            judgments[key] = int(row['relevance'])
    return judgments


def assess(run, queries, judgments, document_ids, k=5, check_only=False):
    if type(k) is not int or k < 1:
        raise ValueError('K must be a positive integer')
    if not queries or any(not isinstance(q, dict) for q in queries):
        raise ValueError('Require nonempty queries')
    expected = {q['query_id']: q for q in queries}
    if len(expected) != len(queries) or len({q['split'] for q in queries}) != 1:
        raise ValueError('Duplicate queries or mixed splits')
    if any(q['split'] not in ('development', 'test') or q['input_type'] not in ('keywords', 'sentence') for q in queries):
        raise ValueError('Invalid split or input type')
    results = {r['query_id']: r for r in run['results']}
    if len(results) != len(run['results']) or set(results) != set(expected):
        raise ValueError('Missing, duplicate, or unexpected results')
    depth = run['config']['top_k']
    if type(depth) is not int or depth < k:
        raise ValueError('Run depth is smaller than K')
    if any(type(g) is not int or g not in (0, 1, 2) for g in judgments.values()):
        raise ValueError('Require integer relevance 0/1/2')
    required, missing, rows = set(), set(), []
    for query in queries:
        result = results[query['query_id']]
        if (result['query'] != query['text'] or result.get('intent_id') != query['intent_id']
                or result.get('input_type') != query['input_type']):
            raise ValueError('Query text or identity mismatch')
        hits = result['hits']
        if not isinstance(hits, list) or len(hits) > depth:
            raise ValueError('Invalid or excessive result depth')
        ids = [h['document_id'] for h in hits]
        if len(ids) != len(set(ids)) or any(doc not in document_ids for doc in ids):
            raise ValueError('Duplicate or corpus-external result document')
        if any(h.get('rank', i) != i for i, h in enumerate(hits, 1)):
            raise ValueError('Rank does not match list order')
        failed = result.get('validation_status', 'valid') != 'valid'
        if failed and hits:
            raise ValueError('Failed question must retain an empty ranking')
        keys = [(query['intent_id'], doc) for doc in ids[:k]]
        required.update(keys)
        missing.update(key for key in keys if key not in judgments)
        rows.append({'query_id': query['query_id'], 'intent_id': query['intent_id'],
                     'input_type': query['input_type'], 'returned_documents': len(ids),
                     'judged_returned_topk': sum(key in judgments for key in keys),
                     'execution_or_ranking_failed': failed, '_keys': keys})
    output = {'protocol': 'evaluation_v02_20261201', 'k': k, 'queries': len(queries),
              'required_topk_pairs': len(required), 'missing_pairs': [list(p) for p in sorted(missing)],
              'metrics_computed': False, 'global_recall': None, 'global_ndcg': None,
              'unavailable_reason': 'Global relevant set and ideal ranking are not established by partial qrels.'}
    if missing or check_only:
        return {**output, 'status': 'needs_judgments' if missing else 'ready'}
    for row in rows:
        grades = [judgments[key] for key in row.pop('_keys')]
        row[f'precision@{k}'] = sum(g > 0 for g in grades) / k
        row[f'dcg@{k}'] = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))
    groups = {}
    for name in ['overall'] + sorted({q['input_type'] for q in queries}):
        selected = rows if name == 'overall' else [r for r in rows if r['input_type'] == name]
        groups[name] = {'queries': len(selected), **{
            metric: sum(r[metric] for r in selected) / len(selected)
            for metric in (f'precision@{k}', f'dcg@{k}')}}
    return {**output, 'status': 'scored', 'metrics_computed': True, 'groups': groups,
            'per_query': rows, 'precision_denominator': k,
            'aggregation': 'macro over all requested queries; failures remain empty rankings'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'queries', 'qrels', 'corpus', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise ValueError('Use a new output file')
        run = json.loads(args.run.read_text(encoding='utf-8'))
        if run['corpus_sha256'] != sha256(args.corpus) or run['queries_sha256'] != sha256(args.queries):
            raise ValueError('Corpus or query hash mismatch')
        queries = [json.loads(line) for line in args.queries.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        ids = set()
        with args.corpus.open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    doc = json.loads(line)['document_id']
                    if doc in ids:
                        raise ValueError('Duplicate corpus document ID')
                    ids.add(doc)
        qrels = load_judgments(args.qrels, {q['intent_id'] for q in queries}, ids)
        result = assess(run, queries, qrels, ids, args.k, args.check_only)
        result.update(corpus_sha256=run['corpus_sha256'], queries_sha256=run['queries_sha256'],
                      qrels_sha256=sha256(args.qrels), method=run.get('method'))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'missing_pairs': result['missing_pairs'],
                      'metrics_computed': result['metrics_computed']}, ensure_ascii=False))
    return 2 if result['missing_pairs'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
