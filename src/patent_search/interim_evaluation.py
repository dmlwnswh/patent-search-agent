"""Read-only interim scoring of HT01-HT10; never tune or rerun the final model."""
import csv
import datetime
import hashlib
import json
from collections import Counter
from pathlib import Path

import patent_search.judgments as final
from patent_search.metrics import metrics
from patent_search.evaluation import assess
from patent_search.retrieval import sha256


def main():
    frozen, all_queries, baseline = final.inputs()
    wanted = {f'HT{i:02}' for i in range(1, 11)}
    queries = [q for q in all_queries if q['intent_id'] in wanted]
    assert len(queries) == 20
    qids = {q['query_id'] for q in queries}
    pool = final.read(final.PACK / 'pool.json')
    entries = [e for e in pool['entries'] if e['intent_id'] in wanted]
    forms = {e['file']: (final.PACK / e['file']).read_bytes() for e in entries}
    _, completed, missing = final.judgments()
    selected_ids = {e['judgment_id'] for e in entries}
    if selected_ids.intersection(missing):
        raise ValueError('Selected intents have missing human judgments')
    if any((final.PACK / name).read_bytes() != raw for name, raw in forms.items()):
        raise ValueError('Selected human forms changed while reading; retry with a fresh snapshot')
    completed = [r for r in completed if r['intent_id'] in wanted]
    grades = {(r['intent_id'], r['document_id']): int(r['relevance']) for r in completed}
    if set(grades) != {(e['intent_id'], e['document_id']) for e in entries}:
        raise ValueError('Human pool identity/coverage differs')
    target = final.RUN / 'v05a_budget4'
    result_bytes = (target / 'results.json').read_bytes()
    manifest_bytes = (target / 'manifest.json').read_bytes()
    agent, manifest = json.loads(result_bytes), json.loads(manifest_bytes)
    selected_path = target / 'selected_queries.jsonl'
    selected_queries = [json.loads(s) for s in selected_path.read_text(encoding='utf-8').splitlines() if s.strip()]
    if selected_queries != all_queries or agent['queries_sha256'] != sha256(selected_path):
        raise ValueError('Final model query identity changed')
    if agent['corpus_sha256'] != baseline['corpus_sha256']:
        raise ValueError('Corpus mismatch')
    executions = [r for r in manifest['runs'] if r['query_id'] in qids]
    if len(executions) != 20 or {r['query_id'] for r in executions} != qids:
        raise ValueError('Wait for all selected final questions to finish; do not omit pending questions')
    ids = set()
    with (final.ROOT / frozen['paths']['corpus']).open(encoding='utf-8') as stream:
        for line in stream:
            ids.add(json.loads(line)['document_id'])
    methods = {}
    for name, source in [('BM25', baseline), ('v05A', agent)]:
        run = {**source, 'results': [r for r in source['results'] if r['query_id'] in qids]}
        topk = assess(run, queries, grades, ids, 5)
        if topk['status'] != 'scored':
            raise ValueError('Missing returned-document judgments')
        by_query = {r['query_id']: r for r in run['results']}
        rows = []
        for query in queries:
            ranked = [h['document_id'] for h in by_query[query['query_id']]['hits'][:5]]
            intent_grades = {d: g for (it, d), g in grades.items() if it == query['intent_id']}
            rows.append(dict(query_id=query['query_id'], intent_id=query['intent_id'],
                input_type=query['input_type'], returned=len(ranked), **metrics(ranked, intent_grades, 5)))
        groups = {}
        for group in ('overall', 'keywords', 'sentence'):
            selected = rows if group == 'overall' else [r for r in rows if r['input_type'] == group]
            groups[group] = {'queries': len(selected)}
            for key in ('precision@5', 'recall@5', 'ndcg@5'):
                values = [r[key] for r in selected if r[key] is not None]
                groups[group][key] = sum(values) / len(values) if values else None
                groups[group][key + '_defined_queries'] = len(values)
        methods[name] = dict(topk=topk, pooled_groups=groups, per_query=rows)
    report = dict(status='interim_only_not_full_final_test', intents=sorted(wanted), queries=20,
        human_pool_pairs=len(grades), human_grade_counts=dict(Counter(grades.values())),
        scope='fixed_human_test_pool_restricted_to_HT01_HT10', primary='macro P@5; failures included',
        global_recall=None, global_ndcg=None, methods=methods,
        execution_validation_counts=dict(Counter(r['validation_status'] for r in executions)),
        citation_validation_counts=dict(Counter(r['citation_status'] for r in executions)),
        failed_questions=[r['query_id'] for r in executions if r['validation_status'] != 'valid'],
        source_progress_at_snapshot=dict(status=manifest['status'], completed=len(manifest['runs'])),
        sources=dict(frozen_protocol_sha256=sha256(final.RUN / 'frozen_config.json'),
            baseline_sha256=sha256(final.RUN / 'bm25_top10.json'),
            model_results_sha256=hashlib.sha256(result_bytes).hexdigest(),
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            judgment_forms_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in forms.items()},
            scoring_code_sha256=sha256(Path(__file__))),
        limitations=['First 10 of 50 final-test intents only; no configuration changes or selective retries.',
                     'Recall/nDCG use these 165 judged intent/document pairs, not the whole corpus.',
                     'Ten paired intents, not 20 independent observations; no significance claim.'])
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9)))
    report['created_at'] = now.isoformat()
    out = final.RUN / ('interim_HT01_HT10_' + now.strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out / 'judgment_forms').mkdir()
    for name, raw in forms.items():
        (out / 'judgment_forms' / name).write_bytes(raw)
    (out / 'model_results.snapshot.json').write_bytes(result_bytes)
    (out / 'model_manifest.snapshot.json').write_bytes(manifest_bytes)
    with (out / 'human_qrels.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['intent_id', 'document_id', 'relevance', 'rationale', 'reviewer'])
        writer.writeheader(); writer.writerows(completed)
    report['sources']['human_qrels_snapshot_sha256'] = sha256(out / 'human_qrels.csv')
    final.write(out / 'comparison.json', report)
    lines = ['# HT01~HT10 최종 테스트 중간 평가', '',
        f'10의도·20질문, 사람 판정 {len(grades)}쌍 전체를 사용했다. 전체 최종 테스트 점수가 아니다.', '',
        '| 방법 | P@5 | 풀 Recall@5 | 풀 nDCG@5 |', '|---|---:|---:|---:|']
    for name, result in methods.items():
        m = result['pooled_groups']['overall']
        lines.append(f"| {name} | {m['precision@5']:.3f} | {m['recall@5']:.3f} | {m['ndcg@5']:.3f} |")
    lines += ['', 'Recall/nDCG는 두 방법에 같은 165쌍의 고정 판정 풀을 적용한 보조 지표다. 전체 코퍼스 재현율이 아니다.', '',
        'HT02_sentence는 API 504 Gateway time-out으로 실행 실패했다. 사전 규칙에 따라 빈 결과·0점으로 포함했고 재실행하지 않았다.',
        f"순위·실행 검증: {report['execution_validation_counts']}. 인용 검증: {report['citation_validation_counts']}.", '',
        '## 의도별 P@5 (단어형·문장형 평균)', '', '| 의도 | BM25 | v05A |', '|---|---:|---:|']
    for intent in sorted(wanted):
        values = [sum(r['precision@5'] for r in methods[name]['per_query'] if r['intent_id'] == intent) / 2
                  for name in ('BM25', 'v05A')]
        lines.append(f'| {intent} | {values[0]:.3f} | {values[1]:.3f} |')
    lines += ['', '사람 판정 원문·실행 결과·실행 상태의 이번 읽기 시점 스냅샷을 같은 폴더에 보존했다.',
        '모델·프롬프트·검색 설정은 고정 상태를 유지한다. 남은 테스트의 실행·판정 완료 후 전체 100질문을 다시 집계한다.', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(dict(output=str(out), metrics={name: value['pooled_groups'] for name, value in methods.items()},
        validation=report['execution_validation_counts'], citations=report['citation_validation_counts']), ensure_ascii=False))


if __name__ == '__main__':
    main()
