"""Verify the v2 public snapshot and reproduce scores using only Python's standard library."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / name).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    manifest = read('manifest.json')
    for name, expected in manifest['artifacts_sha256'].items():
        path = (BASE / name).resolve()
        require(path.is_relative_to(BASE.resolve()), 'Artifact outside snapshot')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'Hash mismatch: ' + name)
    queries_path = BASE / 'queries.jsonl'
    queries = [json.loads(s) for s in queries_path.read_text(encoding='utf-8').splitlines() if s.strip()]
    qhash = hashlib.sha256(queries_path.read_bytes()).hexdigest()
    require(len(queries) == len({q['query_id'] for q in queries}) == 100, 'Require 100 unique queries')
    pairs = defaultdict(list)
    for q in queries:
        require(q['split'] == 'test', 'Invalid split')
        pairs[q['intent_id']].append(q['input_type'])
    require(len(pairs) == 50 and all(sorted(v) == ['keywords', 'sentence'] for v in pairs.values()), 'Require 50 paired intents')
    grades = defaultdict(dict)
    with (BASE / 'qrels.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        it, doc = row['intent_id'], row['document_id']
        require(it in pairs and doc not in grades[it] and row['relevance'] in ('0', '1', '2'), 'Invalid qrels')
        require(row['reviewer'] == 'AI:Codex', 'Unexpected judgment provenance')
        grades[it][doc] = int(row['relevance'])
    require(len(rows) == 844, 'Require 844 judgments')
    summary = read('summary.json')
    require(dict(Counter(str(g) for d in grades.values() for g in d.values())) == summary['grade_counts'], 'Grade count mismatch')
    runs = {name: read(details['run']) for name, details in summary['methods'].items()}
    pool = {(r['intent_id'], h['document_id']) for r in runs['baseline']['results'] for h in r['hits']}
    require(pool == {(it, doc) for it, d in grades.items() for doc in d}, 'Judgment pool mismatch')
    output = {}
    for name, run in runs.items():
        require(run['queries_sha256'] == qhash, 'Query hash mismatch')
        by_id = {r['query_id']: r for r in run['results']}
        require(len(by_id) == len(run['results']) == 100 and set(by_id) == {q['query_id'] for q in queries}, 'Run query mismatch')
        per_query = []
        for q in queries:
            r = by_id[q['query_id']]
            require(r['query'] == q['text'] and r['intent_id'] == q['intent_id'] and r['input_type'] == q['input_type'], 'Query identity mismatch')
            ids = [h['document_id'] for h in r['hits']]
            require(len(ids) == len(set(ids)) and len(ids) <= run['config']['top_k'], 'Invalid ranking depth or duplicates')
            require(all(h['rank'] == i for i, h in enumerate(r['hits'], 1)), 'Invalid ranks')
            require(r['validation_status'] == 'valid' or not ids, 'Failed queries must be empty')
            d = grades[q['intent_id']]
            require(all(doc in d for doc in ids), 'Unjudged hit')
            actual = [d[doc] for doc in ids[:5]]
            found = sum(g > 0 for g in actual)
            relevant = sum(g > 0 for g in d.values())
            dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(actual))
            ideal = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(d.values(), reverse=True)[:5]))
            per_query.append(dict(query_id=q['query_id'], input_type=q['input_type'],
                                  **{'precision@5': found/5, 'recall@5': found/relevant if relevant else None,
                                     'dcg@5': dcg, 'ndcg@5': dcg/ideal if ideal else None}))
        groups = {}
        for group in ('overall', 'keywords', 'sentence'):
            selected = per_query if group == 'overall' else [r for r in per_query if r['input_type'] == group]
            groups[group] = {}
            for key in ('precision@5', 'recall@5', 'ndcg@5', 'dcg@5'):
                values = [r[key] for r in selected if r[key] is not None]
                value = sum(values)/len(values) if values else None
                expected = summary['methods'][name]['groups'][group][key]
                require(value is None and expected is None or value is not None and expected is not None and math.isclose(value, expected, abs_tol=1e-12), 'Score mismatch: ' + name + '/' + group + '/' + key)
                groups[group][key] = value
        output[name] = groups
    agent = runs['batch_reranker']['results']
    require(dict(Counter(r['validation_status'] for r in agent)) == summary['validation_counts'], 'Validation count mismatch')
    require(dict(Counter(r['citation_status'] for r in agent)) == summary['citation_validation_counts'], 'Citation count mismatch')
    print(json.dumps(dict(status='verified', queries=100, judged_pairs=844,
                          metrics={n: g['overall'] for n, g in output.items()}), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
