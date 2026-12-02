# 실험 결과

질문·판정표·사례 목록은 `data/`, 저장 순위·설정·점수는 실험별 폴더에 분리.

| 평가 | 질문 | 판정표 | 결과 |
| --- | --- | --- | --- |
| 개발 | [development.jsonl](../data/queries/development.jsonl) | [development.csv](../data/qrels/development.csv) | [development/summary.json](development/summary.json) |
| v1 | [test_v1.jsonl](../data/queries/test_v1.jsonl) | [test_v1.csv](../data/qrels/test_v1.csv) | [v1/summary.json](v1/summary.json) |
| v2 | [test_v2.jsonl](../data/queries/test_v2.jsonl) | [test_v2.csv](../data/qrels/test_v2.csv) | [v2/summary.json](v2/summary.json) |

공통 파일: `baseline.json`, `batch_reranker.json`, `configuration.json`, `dataset_summary.json`, `summary.json`, `manifest.json`. 개발 실험에는 문서별 조회 4회·8회 순위도 포함.

```powershell
python -m patent_search.verify_results
python -m patent_search.verify_results --version v1
python -m patent_search.verify_results --version v2
```

프로젝트 패키지 설치 후 실행. 원문 코퍼스·모델 인증 없이 저장 순위를 재채점하며, 모델 재실행과는 구분.

관련도 1·2를 관련 문서로 계산하고 P@5 분모는 항상 5. 실패는 빈 순위로 포함하며 인용 오류는 별도 집계. Recall·nDCG는 평가별 판정 풀 기준. [버전 비교](v1_v2_comparison.json)는 질문·판정 풀이 다른 결과이며, 모델 자체의 성능 변화로 해석 불가.

현재 v1·v2 판정표 출처는 AI:Codex. v1의 판정자 표기 정정은 구조 정리 전에 있었던 변경이며, 등급과 순위는 변경 없음. 독립적인 사람 정답으로 보지 않음. v2 수정·선정 과정: [v2 자료](v2/README.md).

각 manifest의 `artifacts_sha256`은 현재 경로 기준, `previous_artifacts_sha256`은 이동 전 공개 자료의 기록. 원문·인용·세션·인증 정보는 공개 자료에서 제외. 이동 전 작업 파일은 로컬 `tmp/layout_20261203_before/`에 별도 보관.
