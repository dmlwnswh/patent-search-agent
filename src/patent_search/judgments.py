"""Prepare blinded human forms and score the fixed final-test pool; never infer labels."""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

from patent_search.metrics import metrics
from patent_search.evaluation import assess, load_judgments
from patent_search.benchmark.protocol import test_queries
from patent_search.retrieval import sha256

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/final_test_20261201'
PACK = ROOT / 'data/patent_final_judgments_20261201'
QRELS = ROOT / 'data/patent_human_authoring_v01/human_qrels_partial.csv'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    if path.exists():
        raise ValueError('Do not overwrite: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def inputs():
    frozen_path = RUN / 'frozen_config.json'
    frozen = read(frozen_path)
    for relative, expected in frozen['protected_sha256'].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError('Frozen input changed: ' + relative)
    queries = test_queries(ROOT / frozen['paths']['queries'])
    baseline = read(RUN / 'bm25_top10.json')
    if (baseline['method'] != 'bm25' or baseline['queries_sha256'] != sha256(ROOT / frozen['paths']['queries'])
            or baseline['corpus_sha256'] != sha256(ROOT / frozen['paths']['corpus'])
            or baseline['config']['top_k'] != 10 or any(baseline['config'][k] != frozen['execution'][k]
                for k in ('k1', 'b', 'tokenizer'))):
        raise ValueError('Baseline does not match frozen final test')
    return frozen, queries, baseline


def prepare():
    if PACK.exists():
        raise ValueError('Human forms already exist; never overwrite edits')
    frozen, queries, baseline = inputs()
    intents = {q['intent_id'] for q in queries}
    expected = {q['query_id']: q for q in queries}
    if {r['query_id'] for r in baseline['results']} != set(expected) or len(baseline['results']) != 100:
        raise ValueError('Baseline requires all 100 unique questions')
    pool = set()
    for result in baseline['results']:
        query = expected[result['query_id']]
        if result['query'] != query['text'] or result['intent_id'] != query['intent_id']:
            raise ValueError('Baseline query identity mismatch')
        pool.update((query['intent_id'], hit['document_id']) for hit in result['hits'][:10])
    with QRELS.open(encoding='utf-8-sig', newline='') as stream:
        known = {(r['intent_id'], r['document_id']): r for r in csv.DictReader(stream) if r['intent_id'] in intents}
    if len(known) != 50:
        raise ValueError('Expected the frozen 50 human test reference judgments')
    pool.update(known)
    wanted = {doc for _, doc in pool}
    records = {}
    with (ROOT / frozen['paths']['corpus']).open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            if record['document_id'] in wanted:
                records[record['document_id']] = record['raw']
    if set(records) != wanted:
        raise ValueError('Unknown pool document')
    PACK.mkdir()
    (PACK / 'evidence').mkdir()
    for doc, raw in records.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', doc):
            raise ValueError('Unsafe source document ID')
        write(PACK / 'evidence' / (doc + '.json'), dict(document_id=doc,
            **{field: raw.get(field, '') for field in ('invention_title', 'abstract', 'claims')}))
    entries, rng = [], random.Random(20261201)
    for index, intent in enumerate(sorted(intents), 1):
        docs = sorted(doc for it, doc in pool if it == intent)
        rng.shuffle(docs)
        filename = f'{index:02}_{intent}.md'
        lines = [f'# {intent} 관련도 판정', '', '검색 방법·순위는 표시하지 않습니다. 각 항목의 relevance, rationale, reviewer만 수정하세요.',
                 '2=주요 조건과 핵심 수단 충족, 1=일부 핵심 요소 관련, 0=핵심 조건과 무관. 미판정은 빈칸으로 유지하세요.',
                 '아래 발췌는 각 필드 첫 600자입니다. 관련도 판단에 부족하면 반드시 연결된 전체 초록·청구항을 읽으세요.', '']
        for q in queries:
            if q['intent_id'] == intent:
                lines.append(f"> {q['input_type']}: {q['text']}")
        for doc in docs:
            jid = f'J{len(entries) + 1:04}'
            original = known.get((intent, doc))
            entry = dict(judgment_id=jid, intent_id=intent, document_id=doc, file=filename, existing=original)
            entries.append(entry)
            raw = records[doc]
            lines += ['', f'## {jid}', '', f'- document_id: {doc}',
                      '- relevance: ' + (original['relevance'] if original else ''),
                      '- rationale: ' + (original['rationale'].replace('\n', ' ') if original else ''),
                      '- reviewer: ' + (original['reviewer'] if original else 'UIJUN'), '',
                      f"[전체 초록·청구항](evidence/{doc}.json)", '', '> 제목: ' + raw.get('invention_title', '')]
            for field in ('abstract', 'claims'):
                lines += ['> ' + field + ': ' + raw.get(field, '')[:600].replace('\n', '\n> ')]
        (PACK / filename).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    metadata = dict(scope='fixed_test_pool_BM25_top10_union_per_intent_plus_existing_human_references',
        frozen_protocol_sha256=sha256(RUN / 'frozen_config.json'), baseline_sha256=sha256(RUN / 'bm25_top10.json'),
        initial_qrels_sha256=sha256(QRELS), pairs=len(entries), prefilled_pairs=len(known),
        new_pairs=len(entries) - len(known), entries=entries)
    write(PACK / 'pool.json', metadata)
    (PACK / 'README.md').write_text(
        '# 최종 테스트 사람 판정\n\n50개의 의도별 Markdown 파일에서 relevance와 근거 rationale을 작성하세요.\n'
        '기존 50쌍은 미리 입력되어 있습니다. 근거를 확인하되 기존 관련도는 보존하세요.\n'
        '모델 추정은 입력하지 않았습니다. 빈칸은 0점이 아닙니다.\n'
        '발췌가 부족하면 evidence 폴더의 전체 초록·청구항을 확인하세요.\n'
        f'\n전체 {len(entries)}쌍, 기존 {len(known)}쌍, 추가 판정 {len(entries)-len(known)}쌍입니다.\n'
        '\n진행 확인: `.venv/Scripts/python.exe src/patent_search/judgments.py status`\n'
        '\n판정 완료 후 채점: `.venv/Scripts/python.exe src/patent_search/judgments.py score`\n', encoding='utf-8')
    print(json.dumps({k: metadata[k] for k in ('pairs', 'prefilled_pairs', 'new_pairs')}))


def judgments():
    metadata = read(PACK / 'pool.json')
    if (metadata['frozen_protocol_sha256'] != sha256(RUN / 'frozen_config.json')
            or metadata['baseline_sha256'] != sha256(RUN / 'bm25_top10.json')
            or metadata['initial_qrels_sha256'] != sha256(QRELS)):
        raise ValueError('Human pool source changed')
    parsed = {}
    for name in sorted({entry['file'] for entry in metadata['entries']}):
        text = (PACK / name).read_text(encoding='utf-8')
        for match in re.finditer(r'^## (J\d{4})\s*\n(.*?)(?=^## |\Z)', text, re.M | re.S):
            jid, block = match.groups()
            if jid in parsed:
                raise ValueError('Duplicate judgment: ' + jid)
            fields = {}
            for key in ('document_id', 'relevance', 'rationale', 'reviewer'):
                values = re.findall(r'^- ' + key + r':([^\n]*)$', block, re.M)
                if len(values) != 1:
                    raise ValueError(f'Missing/duplicate {key}: {jid}')
                fields[key] = values[0].strip()
            parsed[jid] = fields
    if set(parsed) != {entry['judgment_id'] for entry in metadata['entries']}:
        raise ValueError('Missing or unknown judgment sections')
    completed, missing = [], []
    for entry in metadata['entries']:
        row = parsed[entry['judgment_id']]
        if row['document_id'] != entry['document_id']:
            raise ValueError('Changed document identity')
        if entry['existing'] and row['relevance'] != entry['existing']['relevance']:
            raise ValueError('Existing human grade changed; record an explicit correction separately')
        if row['relevance'] == '':
            missing.append(entry['judgment_id']); continue
        if row['relevance'] not in ('0', '1', '2') or not row['rationale'] or not row['reviewer']:
            raise ValueError('Require relevance 0/1/2, source rationale, and reviewer: ' + entry['judgment_id'])
        completed.append(dict(intent_id=entry['intent_id'], **row))
    return metadata, completed, missing


def score():
    frozen, queries, baseline = inputs()
    metadata, completed, missing = judgments()
    if missing:
        print(json.dumps(dict(status='needs_human_judgments', completed=len(completed), remaining=len(missing))))
        return 2
    target = RUN / 'v05a_budget4'
    manifest = read(target / 'manifest.json')
    if (manifest['status'] != 'completed' or len(manifest['runs']) != 100
            or not all(manifest[k] for k in ('inputs_unchanged', 'runtime_sources_unchanged', 'frozen_protocol_unchanged'))):
        raise ValueError('Require complete, unchanged 100-query final execution including failures')
    agent = read(target / 'results.json')
    # The runner serializes a canonical copy; source JSON formatting may differ.
    # Verify each byte hash against its own file, then require identical query objects.
    selected_path = target / 'selected_queries.jsonl'
    selected = [json.loads(s) for s in selected_path.read_text(encoding='utf-8').splitlines() if s.strip()]
    if agent['queries_sha256'] != sha256(selected_path) or selected != queries:
        raise ValueError('Canonical selected questions differ from frozen test questions')
    document_ids = set()
    with (ROOT / frozen['paths']['corpus']).open(encoding='utf-8') as stream:
        for line in stream:
            document_ids.add(json.loads(line)['document_id'])
    grades = {(r['intent_id'], r['document_id']): int(r['relevance']) for r in completed}
    methods = {}
    for name, run in [('BM25', baseline), ('v05A', agent)]:
        topk = assess(run, queries, grades, document_ids)
        if topk['status'] != 'scored':
            raise ValueError('Returned documents outside judged pool')
        by_id = {r['query_id']: r for r in run['results']}
        rows = []
        for q in queries:
            ranked = [h['document_id'] for h in by_id[q['query_id']]['hits'][:5]]
            intent_grades = {d: g for (intent, d), g in grades.items() if intent == q['intent_id']}
            rows.append(dict(query_id=q['query_id'], intent_id=q['intent_id'], input_type=q['input_type'],
                             **metrics(ranked, intent_grades, 5)))
        groups = {}
        for group in ('overall', 'keywords', 'sentence'):
            selected = rows if group == 'overall' else [r for r in rows if r['input_type'] == group]
            groups[group] = {key: sum(r[key] for r in selected if r[key] is not None) / sum(r[key] is not None for r in selected)
                if any(r[key] is not None for r in selected) else None for key in ('precision@5', 'recall@5', 'ndcg@5')}
        methods[name] = dict(topk=topk, pooled_groups=groups, pooled_per_query=rows)
    out = RUN / 'evaluation'
    if out.exists():
        raise ValueError('Final evaluation already exists; do not overwrite')
    out.mkdir()
    with (out / 'human_qrels.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['intent_id', 'document_id', 'relevance', 'rationale', 'reviewer'])
        writer.writeheader(); writer.writerows(completed)
    write(out / 'comparison.json', dict(scope=metadata['scope'], pool_pairs=len(grades),
        queries=100, intents=50, methods=methods, qrels_sha256=sha256(out / 'human_qrels.csv'),
        source_queries_sha256=baseline['queries_sha256'], selected_queries_sha256=agent['queries_sha256'],
        scoring_code_sha256=sha256(Path(__file__)),
        frozen_protocol_sha256=sha256(RUN / 'frozen_config.json'),
        global_recall=None, global_ndcg=None, citation_validation_counts=manifest['citation_validation_counts']))
    print(json.dumps(dict(status='scored', methods={name: value['pooled_groups']['overall'] for name, value in methods.items()})))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'status', 'score'])
    action = parser.parse_args().action
    if action == 'prepare': prepare(); return 0
    if action == 'score': return score()
    metadata, completed, missing = judgments()
    print(json.dumps(dict(pairs=metadata['pairs'], completed=len(completed), remaining=len(missing))))
    return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
