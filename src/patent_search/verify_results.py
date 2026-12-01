"""Reproduce published P@5/pooled Recall/nDCG from saved ranks without the raw corpus."""
import csv
import hashlib
import json
import math
from pathlib import Path

from patent_search.metrics import metrics
from patent_search.evaluation import assess

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = ROOT / 'results'
    manifest = read(folder / 'manifest.json')
    for relative, expected in manifest['artifacts_sha256'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Published snapshot changed: ' + relative)
    reference = read(folder / 'summary.json')
    output = {}
    for split, methods in reference['methods'].items():
        query_path = ROOT / f'data/queries/{split}.jsonl'
        queries = [json.loads(s) for s in query_path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        with (ROOT / 'data/qrels' / (split + '.csv')).open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        grades = {(r['intent_id'], r['document_id']): int(r['relevance']) for r in rows}
        assert len(grades) == len(rows) == reference['judged_pairs'][split]
        ids = {doc for _, doc in grades}
        output[split] = {}
        for name, details in methods.items():
            run = read(folder / details['run'])
            if run['queries_sha256'] != digest(query_path):
                raise ValueError('Query snapshot changed')
            topk = assess(run, queries, grades, ids, k=5)
            if topk['status'] != 'scored':
                raise ValueError('Missing top5 judgments')
            by_id = {r['query_id']: r for r in run['results']}
            scores = []
            for q in queries:
                result = by_id[q['query_id']]
                ranked = [h['document_id'] for h in result['hits'][:5]]
                scoped = {doc: g for (it, doc), g in grades.items() if it == q['intent_id']}
                scores.append(metrics(ranked, scoped, 5))
            macro = {key: sum(r[key] for r in scores) / len(scores)
                     for key in ('precision@5', 'recall@5', 'ndcg@5')}
            for key, expected in details['expected_metrics'].items():
                if not math.isclose(macro[key], expected, abs_tol=1e-12):
                    raise ValueError(f'Score mismatch: {split}/{name}/{key}')
            assert math.isclose(macro['precision@5'], topk['groups']['overall']['precision@5'], abs_tol=1e-12)
            output[split][name] = macro
    print(json.dumps(dict(status='verified', scope=reference['scope'], metrics=output), indent=2))


if __name__ == '__main__':
    main()
