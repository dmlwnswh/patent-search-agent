"""Run pilot development BM25 settings and create blank question authoring forms."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from patent_search.metrics import evaluate, load_qrels
from patent_search.retrieval import BM25, load_corpus, sha256

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare(output):
    if output.exists():
        raise ValueError('Output exists; choose a new directory')
    corpus = ROOT / 'data/patent_search_pilot/patents.jsonl'
    benchmark = ROOT / 'data/patent_search_benchmark_v01'
    dev_path = benchmark / 'dev_queries.jsonl'
    records = load_corpus(corpus)
    ids = {r['document_id'] for r in records}
    queries = [json.loads(s) for s in dev_path.read_text(encoding='utf-8').splitlines() if s.strip()]
    assert queries and all(q['split'] == 'development' for q in queries)
    assert len({q['query_id'] for q in queries}) == len(queries)
    qrels = load_qrels(benchmark / 'silver_qrels.csv', {q['intent_id'] for q in queries}, ids)
    output.mkdir(parents=True)
    summary = []
    for k1 in (0.6, 1.2, 1.8):
        model = BM25(records, k1=k1, b=0.75, tokenizer='mixed')
        run = {'method': 'bm25', 'config': {'k1': k1, 'b': 0.75, 'tokenizer': 'mixed', 'top_k': 10},
               'corpus_sha256': sha256(corpus), 'queries_sha256': sha256(dev_path),
               'judgment_status': 'silver_rule_not_human_gold',
               'results': [{'query_id': q['query_id'], 'query': q['text'],
                            'intent_id': q['intent_id'], 'input_type': q['input_type'],
                            'hits': model.search(q['text'], 10)} for q in queries]}
        metrics = evaluate(run, queries, qrels)
        metrics['judgment_status'] = run['judgment_status']
        metrics['qrels_sha256'] = sha256(benchmark / 'silver_qrels.csv')
        write(output / f'dev_bm25_k{k1}.json', run)
        write(output / f'dev_bm25_k{k1}_metrics.json', metrics)
        summary.append({'k1': k1, 'groups': metrics['groups']})
    write(output / 'parameter_results_silver.json', summary)
    with (benchmark / 'human_qrels_template.csv').open(encoding='utf-8-sig', newline='') as f:
        judgments = list(csv.DictReader(f))
    answers = ROOT / 'runs/pi_patent_v02_final_dev10/answers'
    statuses = Counter()
    for path in sorted(answers.glob('*.txt')):
        if path.name.endswith('.stderr.txt'):
            continue
        try:
            obj = json.loads(path.read_text(encoding='utf-8'))
            statuses['explicit_ranking' if 'ranked_document_ids' in obj else 'missing_explicit_ranking'] += 1
        except (ValueError, TypeError):
            statuses['invalid_json'] += 1
    audit = {'corpus_documents': len(records), 'development_queries': len(queries),
             'development_intents': len({q['intent_id'] for q in queries}),
             'human_qrels_rows': len(judgments),
             'human_qrels_nonblank': sum(bool(r['relevance'].strip()) for r in judgments),
             'v02_answer_status': dict(statuses), 'test_queries_read': False,
             'human_test_ready': False, 'final_parameters_frozen': False,
             'note': 'SILVER dev trials only. No human judgments or authorship fabricated.',
             'code_sha256': sha256(Path(__file__)), 'corpus_sha256': sha256(corpus),
             'development_queries_sha256': sha256(dev_path)}
    write(output / 'readiness.json', audit)
    # Empty authored-test worksheets, not valid executable queries or gold labels.
    with (output / 'human_test_authoring_50.jsonl').open('w', encoding='utf-8') as f:
        for i in range(1, 51):
            f.write(json.dumps({'intent_id': f'H{i:02}', 'split': 'test', 'keywords': '',
                                'sentence': '', 'target': '', 'means': '', 'purpose': '',
                                'author': '', 'reviewer': '', 'status': 'not_authored'}, ensure_ascii=False) + '\n')
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output)
