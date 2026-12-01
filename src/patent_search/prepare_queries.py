"""Prepare source-grounded authoring cards; never fabricate human questions or gold."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(corpus, output):
    if output.exists():
        raise ValueError('Output already exists; preserve existing authoring work')
    groups = defaultdict(list)
    with corpus.open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            raw = record['raw']
            if record['quality_flags'] or len(raw.get('abstract', '')) < 80:
                continue
            label = record['labels'][0]
            groups[label['Ltext']].append(record)
    # Selection independent of retrieval scores. This is a curated authoring aid,
    # not a representative sample of real user questions.
    for rows in groups.values():
        rows.sort(key=lambda r: hashlib.sha256(('20261130:' + r['document_id']).encode()).hexdigest())
    chosen, seen, used_categories = [], set(), set()
    while len(chosen) < 60:
        progress = False
        for group in sorted(groups):
            eligible = [r for r in groups[group] if r['document_id'] not in seen]
            if not eligible:
                continue
            record = next((r for r in eligible if r['labels'][0]['Stext'] not in used_categories), eligible[0])
            seen.add(record['document_id'])
            used_categories.add(record['labels'][0]['Stext'])
            chosen.append(record)
            progress = True
            if len(chosen) == 60:
                break
        if not progress:
            raise ValueError('Not enough eligible source documents')
    output.mkdir(parents=True)
    cases = []
    for i, record in enumerate(chosen):
        development = i < 10
        case_id = f"{'HD' if development else 'HT'}{i + 1 if development else i - 9:02}"
        cases.append({'intent_id': case_id, 'split': 'development' if development else 'test',
                      'source_document_id': record['document_id'],
                      'keywords': '', 'sentence': '', 'target': '', 'means': '', 'purpose': '',
                      'author': '', 'reviewer': '', 'same_intent_verified': False,
                      'status': 'not_authored', 'source_relevance': None,
                      'evidence_field': '', 'evidence_quote': '', 'judgment_reviewer': ''})
    with (output / 'authoring_cases.jsonl').open('w', encoding='utf-8') as stream:
        for row in cases:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    # Source references stay separate from future model-facing query files.
    with (output / 'source_cards.jsonl').open('w', encoding='utf-8') as stream:
        for record in chosen:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    for start in range(0, 60, 10):
        parts = ['# 평가 질문 직접 작성용 검토 자료',
                 '질문/정답은 아직 작성되지 않았습니다. 특허 문구를 복사하기보다 실제 사용자의 요구를 직접 작성하세요.',
                 '단어형과 문장형의 기술 조건은 같아야 합니다. 작성자와 검토자를 기록하세요.',
                 '참고 특허라고 자동으로 2점을 주지 않습니다. 원문을 읽고 관련도와 근거를 판정하세요.',
                 '현재 정답 범위는 참고 후보뿐입니다. 이 자료만으로 전체 Recall/nDCG를 계산할 수 없습니다.\n']
        for case, record in zip(cases[start:start + 10], chosen[start:start + 10]):
            raw = record['raw']; label = record['labels'][0]
            parts += [f"## {case['intent_id']} / {case['split']}",
                      f"분야: {label['Ltext']} / {label['Stext']}",
                      f"문서 ID: {record['document_id']}",
                      f"제목: {raw.get('invention_title', '')}",
                      '\n### 초록\n', raw.get('abstract', ''),
                      '\n### 청구항 앞부분 (최대 2,000자; 전체는 source_cards.jsonl)\n', raw.get('claims', '')[:2000],
                      '\n### 직접 작성\n',
                      '- 대상 / 기술 수단 / 목적:', '- 단어형 질문:', '- 문장형 질문:',
                      '- 작성자 / 검토자:', '- 두 질문이 같은 의도인지:',
                      '- 참고 특허 관련도(0/1/2) / 근거 필드·문구 / 판정자:', '\n---\n']
        filename = '01_development_10.md' if start == 0 else f'{start // 10 + 1:02}_test_{start - 9:02}_{start:02}.md'
        (output / filename).write_text('\n\n'.join(parts), encoding='utf-8')
    manifest = {'status': 'authoring_kit_not_completed_benchmark', 'corpus_sha256': digest(corpus),
                'development_intent_slots': 10, 'test_intent_slots': 50,
                'authored_queries': 0, 'human_judgments': 0,
                'unique_source_documents': len(seen), 'coarse_categories': len(groups),
                'fine_categories_selected': len(used_categories),
                'selection': 'deterministic broad-category round robin; prefer unused fine categories and unflagged records',
                'limitations': ['Corpus-conditioned authoring; not representative of real users.',
                               'Semantic/ patent-family overlap between splits still needs human review.',
                               'Source IDs are references, never relevance gold or model query inputs.',
                               'Complete scoped relevance judgments required before recall/nDCG evaluation.']}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=ROOT / 'data/corpus/patents.jsonl')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/authoring')
    args = parser.parse_args()
    prepare(args.corpus, args.output)
