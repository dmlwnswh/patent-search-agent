"""Export query/rank/grade artifacts; omit raw patents, quotations and private logs."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'evaluation'
SOURCES = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(relative):
    path = ROOT / relative
    SOURCES[relative] = digest(path)
    return json.loads(path.read_text(encoding='utf-8'))


def write(relative, value):
    path = OUT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def export_qrels(original, split):
    SOURCES[original] = digest(ROOT / original)
    with (ROOT / original).open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream)
                if r['intent_id'].startswith('HD' if split == 'development' else 'HT')]
    target = OUT / 'qrels' / (split + '.csv')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8', newline='') as stream:
        columns = ['intent_id', 'document_id', 'relevance', 'reviewer']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: row[k] for k in columns} for row in rows)
    return rows


def main():
    # A second invocation must not quietly replace a release already reviewed.
    if (OUT / 'manifest.json').exists():
        raise ValueError('Public snapshot already exists; use a new version rather than replacing it')
    dev = source('runs/v05a_comparison_20261201/comparison.json')
    test = source('runs/final_test_20261201/evaluation/comparison.json')
    final_manifest = source('runs/final_test_20261201/v05a_budget4/manifest.json')
    assert final_manifest['status'] == 'completed' and final_manifest['inputs_unchanged']
    assert final_manifest['runtime_sources_unchanged'] and final_manifest['frozen_protocol_unchanged']
    config = source('runs/final_test_20261201/frozen_config.json')
    dev_rows = export_qrels('data/patent_human_authoring_v01/human_qrels_partial.csv', 'development')
    test_rows = export_qrels('runs/final_test_20261201/evaluation/human_qrels.csv', 'test')
    assert len(dev_rows) == 182 and len(test_rows) == 830
    methods = {
        'development': {
            'BM25': 'runs/topk_evaluation_readiness_20261201/bm25_run.json',
            'v03_budget4': 'runs/v03_dev4/results.json',
            'v03_budget8': 'runs/v03_dev8_restart1/results.json',
            'v05a_budget4': 'runs/v05a_dev4_r3/results.json'},
        'test': {
            'BM25': 'runs/final_test_20261201/bm25_top10.json',
            'v05A': 'runs/final_test_20261201/v05a_budget4/results.json'}}
    snapshots = {}
    for split, paths in methods.items():
        query_path = ROOT / f'data/patent_human_authoring_v01/{split}_queries.jsonl'
        SOURCES[str(query_path.relative_to(ROOT))] = digest(query_path)
        queries = [json.loads(s) for s in query_path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        expected = {q['query_id']: q for q in queries}
        snapshots[split] = {}
        for name, relative in paths.items():
            run = source(relative)
            assert len(run['results']) == len(expected)
            assert {r['query_id'] for r in run['results']} == set(expected)
            results = []
            for result in run['results']:
                query = expected[result['query_id']]
                assert result['query'] == query['text'] and result['intent_id'] == query['intent_id']
                results.append(dict(query_id=query['query_id'], intent_id=query['intent_id'],
                    input_type=query['input_type'], query=query['text'],
                    validation_status=result.get('validation_status', 'valid'),
                    hits=[dict(rank=i, document_id=hit['document_id'])
                          for i, hit in enumerate(result['hits'], 1)]))
            output = dict(method=run['method'], config=run['config'], corpus_sha256=run['corpus_sha256'],
                corpus_documents=run['corpus_documents'], queries_sha256=digest(query_path),
                original_queries_sha256=run['queries_sha256'], results=results,
                scope='published_ranks_for_score_reproduction_not_new_model_execution')
            destination = f'runs/{split}/{name}.json'
            write(destination, output)
            macro = dev['methods'][name]['macro'] if split == 'development' else test['methods'][name]['pooled_groups']['overall']
            snapshots[split][name] = dict(run=destination, expected_metrics=macro)
    write('results.json', dict(k=5, gain='2^grade-1', methods=snapshots,
        scope='separate_fixed_judged_pools_for_development_and_test',
        judged_pairs=dict(development=182, test=830), global_recall=None, global_ndcg=None,
        final_validation_counts=final_manifest['validation_counts'],
        final_citation_validation_counts=final_manifest['citation_validation_counts']))
    cases_path = ROOT / 'data/patent_human_authoring_v01/authoring_cases.jsonl'
    SOURCES[str(cases_path.relative_to(ROOT))] = digest(cases_path)
    cases = [json.loads(s) for s in cases_path.read_text(encoding='utf-8').splitlines() if s.strip()]
    write('dataset_summary.json', dict(development_intents=10, development_queries=20,
        test_intents=50, test_queries=100, author_counts=dict(Counter(c['author'] for c in cases)),
        authoring='User-edited source-grounded Markdown; early AI draft benchmark is separate.',
        final_additional_judgments='780 pairs read and judged directly, confirmed by the author on 2026-12-01.',
        final_grade_counts=dict(Counter(r['relevance'] for r in test_rows)),
        independent_review=False, source_patent_corpus_included=False,
        quotations_and_judgment_rationales_included=False))
    write('experiment_config.json', dict(execution=config['execution'], evaluation=config['evaluation'],
        corpus_sha256=final_manifest['corpus_sha256'], corpus_documents=49787,
        original_frozen_config_sha256=digest(ROOT / 'runs/final_test_20261201/frozen_config.json'),
        source_code_sha256=final_manifest['code_sha256'], no_test_tuning=True))
    artifacts = {str(p.relative_to(OUT)): digest(p) for p in sorted(OUT.rglob('*'))
                 if p.is_file() and p.suffix in ('.csv', '.json')}
    write('manifest.json', dict(version='20261201_v1', scope='public_evaluation_snapshot',
        source_sha256=SOURCES, artifacts_sha256=artifacts,
        omitted=['raw patent documents', 'source quotations and rationales', 'model conversations',
                 'raw tool logs and sessions', 'credentials and local absolute paths']))
    print(json.dumps(dict(exported_artifacts=len(artifacts), development_pairs=182, test_pairs=830)))


if __name__ == '__main__':
    main()
