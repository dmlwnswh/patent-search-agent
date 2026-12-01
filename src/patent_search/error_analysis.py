"""Audit completed batch-reranker errors without changing results, labels, or model settings."""
import csv
import difflib
import hashlib
import json
from collections import Counter
from pathlib import Path

import patent_search.judgments as final
from patent_search.metrics import metrics
from patent_search.retrieval import sha256


def main():
    frozen, queries, baseline = final.inputs()
    root, run = final.ROOT, final.RUN
    target = run / 'v05a_budget4'
    sources = {}

    def raw(path):
        data = path.read_bytes()
        sources[str(path.relative_to(root))] = hashlib.sha256(data).hexdigest()
        return data

    def read(path):
        return json.loads(raw(path))

    manifest = read(target / 'manifest.json')
    assert manifest['status'] == 'completed' and len(manifest['runs']) == 100
    assert all(manifest[k] for k in ('inputs_unchanged', 'runtime_sources_unchanged', 'frozen_protocol_unchanged'))
    agent = read(target / 'results.json')
    scored = read(run / 'evaluation/comparison.json')
    qrels_path = run / 'evaluation/human_qrels.csv'
    raw(qrels_path)
    assert sha256(qrels_path) == scored['qrels_sha256']
    with qrels_path.open(encoding='utf-8', newline='') as stream:
        human_rows = list(csv.DictReader(stream))
    human = {(r['intent_id'], r['document_id']): r for r in human_rows}
    assert len(human) == 830
    query_by_id = {q['query_id']: q for q in queries}
    by_baseline = {r['query_id']: r for r in baseline['results']}
    by_agent = {r['query_id']: r for r in agent['results']}
    assert set(by_agent) == set(query_by_id)
    raw(run / 'bm25_top10.json'); raw(run / 'frozen_config.json')
    # Independently recompute per-query metrics and compare with the frozen score artifact.
    for name, by_id in [('BM25', by_baseline), ('v05A', by_agent)]:
        saved = {r['query_id']: r for r in scored['methods'][name]['pooled_per_query']}
        for qid, result in by_id.items():
            grades = {d: int(r['relevance']) for (it, d), r in human.items() if it == result['intent_id']}
            value = metrics([h['document_id'] for h in result['hits'][:5]], grades, 5)
            assert all(abs(value[k] - saved[qid][k]) < 1e-12 for k in value)

    failures, citation_cases, regressions, ranking_only = [], [], [], []
    confusion, span_statuses = Counter(), Counter()
    validations = {}
    missing_citations = 0
    for execution in manifest['runs']:
        qid = execution['query_id']; query = query_by_id[qid]
        validation = read(target / (qid + '.validation.json'))
        validations[qid] = validation
        registry, calls, reviewed, tool_errors = {}, [], {}, []
        log_paths = sorted((target / 'logs' / qid).glob('*.jsonl'))
        assert len(log_paths) <= 1
        for log_path in log_paths:
            for number, line in enumerate(raw(log_path).decode('utf-8').splitlines(), 1):
                event = json.loads(line); data = event.get('data', {})
                reference = dict(path=str(log_path.relative_to(root)), line=number)
                if event['event'] == 'tool_admitted':
                    calls.append(dict(name=data['toolName'], params=data['params'], source=reference))
                if event['event'] != 'tool_result': continue
                if data.get('isError'):
                    tool_errors.append(reference); continue
                for doc in data.get('result', {}).get('details', {}).get('documents', []):
                    reviewed.setdefault(doc['candidate_id'], set()).update(r['field'] for r in doc['reads'])
                    for read_field in doc['reads']:
                        for span in read_field['evidence_spans']:
                            registry[span['span_id']] = {**span, 'source': reference}
        if validation['status'] != 'valid':
            raw_answer = raw(target / (qid + '.answer.txt'))
            error = dict(query_id=qid, question=query['text'], status=validation['status'],
                validator_error=validation.get('error'), calls=calls, reviewed_candidates=sorted(reviewed),
                expected_candidates=10, tool_error_results=tool_errors, answer_bytes=len(raw_answer))
            if qid == 'HT02_sentence':
                stderr = raw(target / (qid + '.stderr.txt')).decode('utf-8')
                assert 'OpenAI API error (504)' in stderr
                error['observed_cause'] = 'OpenAI API HTTP 504 Gateway time-out; no final answer'
            elif qid == 'HT12_keywords':
                assert [c['name'] for c in calls] == ['get_candidates'] * 3 + ['read_patents']
                assert sorted(reviewed) == [f'C{i:02}' for i in range(1, 6)]
                error['observed_cause'] = 'Three candidate lookups consumed budget; only C01-C05 read; C06-C10 absent'
            failures.append(error)
        if validation['citations']['status'] == 'fail':
            citation = validation['citations']
            missing = citation.get('uncited_ranked_document_ids', [])
            missing_citations += len(missing)
            unknown = []
            for outcome in citation['outcomes']:
                span_statuses[outcome['status']] += 1
                if outcome['status'] == 'unknown_span_in_this_question':
                    sid = outcome['span_id']
                    nearest = difflib.get_close_matches(sid, registry, n=1, cutoff=.9)
                    unknown.append(dict(submitted_span_id=sid, submitted_length=len(sid),
                        diagnostic_only_nearest=[dict(span_id=n, document_id=registry[n]['document_id'],
                            similarity=difflib.SequenceMatcher(None, sid, n).ratio(), source=registry[n]['source']) for n in nearest]))
            citation_cases.append(dict(query_id=qid, question=query['text'],
                ranked_documents=validation['ranked_document_ids'], requested=citation.get('requested'),
                resolved=citation.get('resolved'), missing_documents=missing, unknown_spans=unknown,
                mechanism='unknown_span_and_missing_coverage' if unknown else 'missing_document_coverage',
                outcomes=citation['outcomes']))
        resolved_path = target / (qid + '.resolved.json')
        estimates = {}
        if resolved_path.exists():
            resolved = read(resolved_path)
            estimates = {r['document_id']: r for r in resolved['candidate_assessments']}
            for doc, estimate in estimates.items():
                confusion[(int(human[(query['intent_id'], doc)]['relevance']), estimate['relevance'])] += 1
        b = next(r for r in scored['methods']['BM25']['pooled_per_query'] if r['query_id'] == qid)
        a = next(r for r in scored['methods']['v05A']['pooled_per_query'] if r['query_id'] == qid)
        if a['precision@5'] < b['precision@5']:
            ranked = {h['document_id'] for h in by_agent[qid]['hits']}
            dropped = []
            for hit in by_baseline[qid]['hits'][:5]:
                doc = hit['document_id']; row = human[(query['intent_id'], doc)]
                if int(row['relevance']) > 0 and doc not in ranked:
                    dropped.append(dict(document_id=doc, title=hit['title'], human_grade=int(row['relevance']),
                        human_rationale=row['rationale'], model_assessment=estimates.get(doc)))
            false_negative = sum(d['model_assessment'] is not None and d['model_assessment']['relevance'] == 0 for d in dropped)
            positive_omitted = sum(d['model_assessment'] is not None and d['model_assessment']['relevance'] > 0 for d in dropped)
            regressions.append(dict(query_id=qid, question=query['text'], baseline=b, agent=a,
                returned=len(ranked), status=validation['status'], dropped_relevant_baseline_top5=dropped,
                human_related_assessed_zero=false_negative, assessed_related_but_omitted=positive_omitted,
                policy_warnings=validation.get('recommendation_policy_warnings', [])))
        elif a['ndcg@5'] < b['ndcg@5'] - 1e-12:
            rankings = {}
            for name, source in [('BM25', by_baseline), ('v05A', by_agent)]:
                rankings[name] = [dict(rank=h['rank'], document_id=h['document_id'],
                    human_grade=int(human[(query['intent_id'], h['document_id'])]['relevance']),
                    model_grade=estimates[h['document_id']]['relevance']) for h in source[qid]['hits'][:5]]
            ranking_only.append(dict(query_id=qid, question=query['text'], baseline=b, agent=a, rankings=rankings))
    assert len(failures) == 2 and len(citation_cases) == 9 and len(regressions) == 13 and len(ranking_only) == 2
    assert sum(confusion.values()) == 980
    summary = dict(scope='post_test_error_analysis_only_no_model_changes_or_reruns',
        queries=100, human_pool_pairs=830, execution_failures=failures, citation_failures=citation_cases,
        precision_regressions=regressions, ndcg_only_regressions=ranking_only,
        citation_mechanisms=dict(Counter(c['mechanism'] for c in citation_cases)),
        missing_ranked_document_citations=missing_citations,
        unknown_span_references=sum(len(c['unknown_spans']) for c in citation_cases),
        candidate_assessment_confusion={f'human_{h}_model_{m}': n for (h,m),n in sorted(confusion.items())},
        candidate_assessment_occurrences=sum(confusion.values()),
        human_related_model_zero=sum(n for (h,m),n in confusion.items() if h>0 and m==0),
        human_zero_model_related=sum(n for (h,m),n in confusion.items() if h==0 and m>0),
        regression_partial_boundary_cases=sum(r['human_related_assessed_zero']>0 for r in regressions),
        regression_positive_omission_cases=sum(r['assessed_related_but_omitted']>0 for r in regressions),
        source_sha256=sources, analysis_code_sha256=sha256(Path(__file__)))
    out = run / 'error_analysis_20261201'
    if out.exists(): raise ValueError('Do not overwrite prior analysis')
    # Recheck every file read to ensure this analysis describes one stable final run.
    assert all(sha256(root / relative) == expected for relative, expected in sources.items())
    out.mkdir()
    final.write(out / 'analysis.json', summary)
    with (out / 'precision_regressions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['query_id','baseline_p5','v05a_p5','returned','status','human_related_assessed_zero','assessed_related_but_omitted'])
        writer.writeheader()
        for r in regressions:
            writer.writerow(dict(query_id=r['query_id'], baseline_p5=r['baseline']['precision@5'],
                v05a_p5=r['patent_search.baseline']['precision@5'], **{k:r[k] for k in ['returned','status','human_related_assessed_zero','assessed_related_but_omitted']}))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['execution_failures','citation_failures','precision_regressions','ndcg_only_regressions','source_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
