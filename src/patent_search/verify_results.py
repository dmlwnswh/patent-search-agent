"""Verify saved development/v1/v2 ranks on their own judgment pools."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from patent_search.metrics import evaluate
from patent_search.evaluation import assess

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(version, root=ROOT):
    if version not in ('development', 'v1', 'v2'):
        raise ValueError('Unknown evaluation version')
    root = Path(root).resolve()
    folder = root / 'results' / version
    manifest = read(folder / 'manifest.json')
    for relative, expected in manifest['artifacts_sha256'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError('Published snapshot changed: ' + relative)
    reference = read(folder / 'summary.json')
    split = 'development' if version == 'development' else 'test_' + version
    query_path = root / 'data/queries' / (split + '.jsonl')
    queries = [json.loads(s) for s in query_path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    with (root / 'data/qrels' / (split + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    grades = {}
    for r in rows:
        key = r['intent_id'], r['document_id']
        if key in grades or r['relevance'] not in ('0', '1', '2'):
            raise ValueError('Duplicate or invalid judgments')
        grades[key] = int(r['relevance'])
    if len(grades) != reference['judged_pairs'] or len(queries) != reference['queries']:
        raise ValueError('Judgment/query count mismatch')
    intent_grades = {it: {d: g for (i, d), g in grades.items() if i == it}
                     for it in {q['intent_id'] for q in queries}}
    ids = {doc for _, doc in grades}
    output = {}
    for name, details in reference['methods'].items():
        path = (folder / details['run']).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError('Run outside experiment directory')
        run = read(path)
        if run['queries_sha256'] != digest(query_path):
            raise ValueError('Query snapshot changed')
        topk = assess(run, queries, grades, ids, k=5)
        if topk['status'] != 'scored':
            raise ValueError('Missing top5 judgments')
        pooled = evaluate(run, queries, intent_grades, cutoffs=(5,))
        groups = {}
        for group, values in pooled['groups'].items():
            groups[group] = {key: values[key] for key in ('precision@5', 'recall@5', 'ndcg@5')}
            groups[group]['dcg@5'] = topk['groups'][group]['dcg@5']
            for key, value in groups[group].items():
                expected = details['groups'][group][key]
                if not (value is None and expected is None) and not (value is not None and expected is not None and math.isclose(value, expected, abs_tol=1e-12)):
                    raise ValueError(f'Score mismatch: {version}/{name}/{group}/{key}')
        if name == 'batch_reranker' and version in ('v1', 'v2'):
            if dict(Counter(r['validation_status'] for r in run['results'])) != reference['validation_counts']:
                raise ValueError('Execution count mismatch')
            if version == 'v2' and dict(Counter(r['citation_status'] for r in run['results'])) != reference['citation_validation_counts']:
                raise ValueError('Citation count mismatch')
        output[name] = groups
    return dict(status='verified', version=version, queries=len(queries), judged_pairs=len(grades),
                metrics={name: groups['overall'] for name, groups in output.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=('all', 'development', 'v1', 'v2'), default='all')
    args = parser.parse_args(argv)
    versions = ('development', 'v1', 'v2') if args.version == 'all' else (args.version,)
    print(json.dumps(dict(status='verified', evaluations={v: verify(v) for v in versions}), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
