"""Create AI-assisted question examples separately from human authoring records."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / 'data/patent_human_authoring_v01'
EXAMPLES = [
    ('양자컴퓨터 게이트 회로 출력 비교 충실도 추정',
     '양자 게이트로 회로를 구성하고 실제 측정 결과와 계산 결과를 비교해서 양자컴퓨터의 충실도를 추정하는 기술을 찾아줘.',
     '양자컴퓨터의 동작 신뢰성', '게이트 샘플링과 실제·계산 출력 비교', '회로 충실도 추정'),
    ('무선통신 오류 코드블록 부분 재전송',
     '무선통신에서 데이터 전체를 다시 보내지 않고 재전송이 필요한 코드 블록만 보내는 기술을 찾아줘.',
     '무선 데이터 재전송', '재전송 대상 코드 블록 선택', '필요한 블록만 재전송'),
    ('유도무기 비행 위치 자세 실시간 영상 연속 시뮬레이션',
     '유도무기의 비행 위치와 자세를 실시간 영상에 반영하면서 시뮬레이션을 끊김 없이 이어가는 시스템을 찾아줘.',
     '유도무기 영상 시뮬레이션', '위치·자세 정보의 실시간 전달과 동작 제어', '연속적인 시뮬레이션'),
    ('산업용 이송로봇 고속 동작 볼조인트 이탈 방지',
     '산업용 이송로봇이 빠르게 움직일 때 로봇 팔의 볼 조인트가 연결 부위에서 빠지지 않도록 하는 구조를 찾아줘.',
     '이송로봇 팔 연결부', '볼 조인트와 이탈방지부재', '고속 동작 중 연결부 이탈 방지'),
    ('대두 단백질 물 추출 산성화 콩 냄새 저감',
     '대두 단백질을 물로 추출하고 산성화해서 콩 냄새가 적은 식품·음료용 단백질 원료를 만드는 방법을 찾아줘.',
     '식품·음료용 대두 단백질', '물 추출과 산성화', '콩 냄새가 적은 원료 제조'),
    ('PILRA 항체 리간드 결합 차단 골수세포 기능장애',
     'PILRA에 결합해 리간드와의 결합을 차단하는 항체를 골수 세포 기능장애 관련 질환에 사용하는 기술을 찾아줘.',
     '골수 세포 기능장애 관련 질환', 'PILRA 항체를 이용한 리간드 결합 차단', '관련 질환의 치료'),
    ('탄소섬유 랜덤매트 섬유다발 제어 인장강도',
     '탄소섬유와 수지를 포함하는 랜덤 매트에서 섬유 다발의 구성과 두께를 조절해 인장강도가 높은 복합재료를 얻는 기술을 찾아줘.',
     '탄소섬유 강화 복합재료', '랜덤 매트의 섬유 다발 구성과 두께 제어', '높은 인장강도 확보'),
    ('DME 수증기 플라즈마 수소 생산 연료전지',
     'DME를 수증기 플라즈마와 반응시켜 수소를 만들고 그 수소를 연료전지에 공급해 전기를 생산하는 시스템을 찾아줘.',
     '연료전지 발전', 'DME와 수증기 플라즈마의 반응', '수소 생산과 전기에너지 생성'),
    ('고정익 무인기 추력 제어 기울기 수직이착륙',
     '추력부의 방향을 바꾸지 않고 추력 크기로 기체의 기울기를 조절해서 전진 비행과 수직 이착륙을 하는 고정익 무인기를 찾아줘.',
     '수직 이착륙 고정익 무인기', '추력 값으로 기체 기울기 제어', '추력부 방향 변경 없이 전진과 수직 이착륙'),
    ('침수 예측 강우 월류량 NARX SOM 침수지도',
     '강우량과 하수관 월류량을 NARX 신경망으로 분석하고 SOM 기반 침수지도와 결합해서 지역의 침수 범위를 예측하는 기술을 찾아줘.',
     '지역 침수 범위', 'NARX 월류량 예측과 SOM 침수지도 결합', '강우에 따른 침수 예측'),
]


def main():
    target = FOLDER / 'question_examples_10.jsonl'
    notes = FOLDER / 'question_examples_10.md'
    if target.exists() or notes.exists():
        raise ValueError('Examples already exist; preserve earlier output')
    sources = [json.loads(line) for line in (FOLDER / 'source_cards.jsonl').read_text(encoding='utf-8').splitlines()][:10]
    rows = []
    parts = ['# 평가 질문 예시 10개',
             '참고 특허를 바탕으로 구성한 질문 예시입니다. 참고 문서 ID는 검색 입력에 넣지 않습니다. 관련도 정답은 별도 판정해야 합니다.']
    for i, (source, example) in enumerate(zip(sources, EXAMPLES), 1):
        keywords, sentence, subject, means, purpose = example
        row = {'intent_id': f'HD{i:02}', 'split': 'development',
               'keywords': keywords, 'sentence': sentence,
               'target': subject, 'means': means, 'purpose': purpose,
               'reference_document_id': source['document_id'],
               'reference_title': source['raw']['invention_title'],
               'reference_field': 'abstract', 'reference_start': 0,
               'reference_text': source['raw']['abstract'],
               'provenance': 'AI-assisted example; not human-authored evaluation data',
               'human_reviewed': False, 'relevance': None}
        rows.append(row)
        parts += [f"## {row['intent_id']} — {row['reference_title']}",
                  f'**단어형:** {keywords}', f'**문장형:** {sentence}',
                  f'**조건:** 대상: {subject} / 수단: {means} / 목적: {purpose}',
                  f"**참고 특허:** {source['document_id']}",
                  '**확인할 근거:** 초록\n\n' + source['raw']['abstract']]
    target.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    notes.write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
    print('Created 10 paired examples; human authoring sheets unchanged.')


if __name__ == '__main__':
    main()
