# 자연어 질의 기반 특허 검색 에이전트

## 프로젝트 소개

기술을 설명하면 관련 특허와 원문 근거를 찾아주는 NLP 기말 프로젝트다. BM25로 후보를 찾고, LLM이 초록·청구항을 검토해 질문의 조건에 맞는 특허를 추천한다. 기존 LLM과 Pi를 활용했으며 모델 학습이나 파인튜닝은 수행하지 않았다.

## 시스템 구조

```mermaid
flowchart TD
    A[한국어 질문] --> B[BM25 검색: 상위 10개 후보 고정]
    B --> C[Pi에서 LLM 실행]
    C --> D[get_candidates: 후보 목록 조회]
    D --> E[read_patents: 최대 5문서씩 초록·청구항 조회]
    E --> F[후보별 관련도 판단 및 최대 5개 추천]
    F --> G[하네스: 순위·조회 기록·인용 검증]
    G --> H[추천 특허와 원문 근거 출력]
```

BM25 상위 10개를 고정하고 최대 5문서씩 원문을 읽어 최대 5개를 추천한다. 후보 조회 1회와 원문 배치 조회 2회가 기본 흐름이며, 실패 호출을 포함해 질문당 4회로 제한한다. 추가 검색이나 질의 확장은 하지 않는다.

## 사용 기술

Python 3.11 이상과 JavaScript ES Modules를 사용한다. 모델은 OpenAI `gpt-6-luna`(thinking `low`), 실행기는 Pi coding agent다. NumPy·SciPy·scikit-learn은 초기 TF-IDF·LSA 비교 등에 사용했다. 라이브러리 버전은 [requirements.txt](requirements.txt)와 [pyproject.toml](pyproject.toml)에서 확인할 수 있다. 실행 환경은 Windows PowerShell과 수업용 Linux Docker 이미지다.

## 주요 구현

BM25 검색기, 원문 조회 도구, 도구 호출·출력 검증 하네스(Harness)를 구현했다. LLM 추론과 도구 실행 기반은 외부 모델과 Pi를 사용했다. 질문·관련도 판정의 작성 과정에는 스크립트와 AI 보조를 사용했으며, 최종 질문 작성·수정과 추가 관련도 판정은 사람이 수행했다.

- `retrieval.py`: 제목·초록·청구항 검색, 단어와 한글 문자 bigram 토큰화
- `reranker/`: 배치 조회, 후보별 관련도 평가, 후보 번호·인용 조각 ID 해석
- `single_reader/`, `citation_reader/`: 문서별 조회와 인용 위치 오류 개선 실험
- `evaluation.py`, `metrics.py`, `verify_results.py`: 채점과 저장 결과 무결성 확인
- `web.py`, `web_ui.py`: 로컬 검색 화면과 원문 열람

원문은 필드별 최대 600자씩 제공하고 `next_start`로 다음 구간을 읽는다. 모든 후보의 초록·청구항 조회 기록을 요구하지만 각 필드를 끝까지 읽도록 강제하지는 않는다. 검증기는 호출 한도·최종 JSON·후보 번호·인용 문구와 위치를 검사한다. 모델이 낸 순위와 추천 수를 자동 보충하거나 수정하지 않으며, 인용 검증은 검색 관련도와 별도로 기록한다.

출력한 `C01` 등의 후보 번호는 고정 후보표에서 실제 특허 ID로 바꾼다. 인용은 같은 질문에서 성공적으로 조회한 원문 조각만 허용한다. 모르는 후보 번호나 잘못 복사한 인용 ID를 추정해 고치지 않는다. 관련 후보가 적으면 추천 수가 5개보다 작을 수 있으며 그 부족분도 평가에 반영한다.

```text
.
├── src/patent_search/       # 검색, 원문 검토, 검증, 웹 실행
├── data/queries/           # 개발·테스트 질문
├── data/qrels/             # 관련도 판정
├── results/                # 저장된 순위·점수·설정·해시
├── docs/                   # 실험, 평가, 오류 분석, 사용법
├── tests/                  # Python 테스트 (JS 테스트는 각 구현 폴더)
├── reports/project_report.docx
├── scripts/manage.ps1      # 수업용 Docker 관리
├── pyproject.toml
├── requirements.txt
├── Dockerfile
└── compose.yaml
```

## 실행 방법

PowerShell에서 설치하고 저장된 결과를 재채점한다.

```powershell
git clone https://github.com/dmlwnswh/patent-search-agent patent-search-agent
cd patent-search-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m patent_search.verify_results
```

원본 특허 코퍼스는 공개 저장소에 포함하지 않았다. 위 재채점은 원본 특허나 모델 연결 없이 개발 4조건·테스트 2조건의 해시와 점수를 확인하며 성공하면 `"status": "verified"`를 출력한다. 전체 검색 실험 재현에는 원본 코퍼스, Pi·모델 인증, 수업용 Docker 환경과 보관된 고정 설정·로그가 추가로 필요하다.

환경을 갖춘 로컬에서는 다음과 같이 웹을 실행한다. 코퍼스 위치와 Docker 준비 사항은 [사용법](docs/usage.md)을 참고한다.

```powershell
docker compose run --rm -d --name patent-search-web -p 127.0.0.1:8766:8765 patent -m patent_search.web --host 0.0.0.0
```

브라우저에서 [로컬 검색 화면](http://127.0.0.1:8766)을 연다. 질문에 대상·목적·핵심 수단을 구체적으로 적으면 추천 특허와 원문 인용을 확인할 수 있다. ‘특허 원문 보기’에서 전체 초록·청구항을 펼쳐 읽는다. 첫 시작은 BM25 인덱스 구축 때문에 수 분 걸릴 수 있고 이후 응답 시간은 모델/API 상태에 따라 달라진다.

종료는 `docker stop patent-search-web`으로 한다. 질문·후보·조회·모델 답변·검증 기록은 `runs/interactive/`에 질문별로 저장된다. 모델 실행 실패를 BM25 결과로 대신 표시하지 않으며 새 질문의 관련도 정답을 자동으로 확정하지 않는다.

## 평가데이터 및 평가 방법

최종 데이터는 원천 특허를 읽고 사람이 작성·수정한 검색 의도별 단어형·문장형 질문이다. 초기 AI 생성 질의와 어휘 규칙 기반 임시 판정 실험은 별도로 구분한다.

| 구분 | 검색 의도 | 질문 | 관련도 판정 쌍 |
|---|---:|---:|---:|
| 개발 | 10 | 20 | 182 |
| 최종 테스트 | 50 | 100 | 830 |

[50개 의도·질문 HTML](docs/evaluation_cases_50.html) · [50행 CSV](data/evaluation_cases_50.csv). 질문은 `data/queries/`, 판정은 `data/qrels/`에 있다. 같은 의도의 두 질문은 같은 split과 판정을 공유한다. `test.jsonl`의 한 질문은 다음과 같다.

```json
{
  "query_id": "HT01_keywords",
  "intent_id": "HT01",
  "split": "test",
  "input_type": "keywords",
  "text": "해양구조물 오일 채취장비 해수 청수 자동 전환 공급 시스템",
  "author": "UIJUN"
}
```

판정 CSV의 열은 `intent_id,document_id,relevance,reviewer`다. 관련도는 2점(대상·문제와 핵심 수단 관련), 1점(일부 핵심 요소 관련), 0점(무관)이다.

BM25 상위 5개와 같은 검색기의 상위 10개를 재정렬한 최대 5개를 비교한다. 코퍼스는 49,787건, BM25는 `k1=1.2`, `b=0.75`, `tokenizer=mixed`다. 개발 비교 후 최종 설정을 고정하고 테스트 100질문을 각 1회 실행했다. 질문당 600초·도구당 300초이며 실패 질문을 선택적으로 재실행하지 않았다.

주 지표 P@5는 관련도 1·2인 문서 수를 5로 나눈다. 추천 수가 적어도 분모는 5이고, 실행·순위 검증 실패는 빈 순위·0점으로 평균에 포함한다. 보조 지표는 고정 판정 풀 기준 Recall@5와 nDCG@5(`gain=2^등급−1`)다. 미판정 문서를 0점으로 바꾸지 않는다.

테스트 풀은 의도별 두 질문의 BM25 상위 10개 합집합과 기존 참고 문서다. 기존 50쌍에 사람이 원문을 읽고 판정한 780쌍을 더했다(0점 526·1점 249·2점 55쌍). 전체 코퍼스의 완전한 정답 집합은 아니다. 자세한 작성·판정·실패 처리 규칙은 [평가 방법](docs/evaluation.md), 실행 조건은 [configuration.json](results/configuration.json)에 있다.

## 실험 결과

### 개발 실험

개발 점수는 설정 선택에 사용한 탐색 결과다. 배치 방식은 순위 검증 20개가 통과했고 인용 검증은 19개 통과·1개 실패였다. 단일 실행으로 얻은 개발 점수를 독립 테스트의 성능이나 통계적 우위로 해석하지 않는다.

| 방법        | 호출 한도 |   P@5 | 풀 Recall@5 | 풀 nDCG@5 | 평균 추천 수 |
| ----------- | --------: | ----: | ----------: | --------: | -----------: |
| BM25        |         — | 0.620 |       0.541 |     0.812 |         5.00 |
| 문서별 조회 |         4 | 0.240 |       0.218 |     0.620 |         1.20 |
| 문서별 조회 |         8 | 0.310 |       0.264 |     0.684 |         1.60 |
| 배치 재정렬 |         4 | 0.690 |       0.570 |     0.889 |         3.85 |


문서별 조회는 반환한 문서의 관련 비중이 높았지만 추천 수가 부족했다. 배치 조회와 함께 후보 전체 평가·출력 형식도 바꿨으므로 성능 차이를 배치 조회 하나의 효과로 해석할 수 없다. 충분한 호출 예산을 준 문서별 조회와 배치 조회의 비교는 수행하지 않았다.

### 최종 테스트

| 입력 유형     | 방법        |   P@5 | 풀 Recall@5 | 풀 nDCG@5 |
| ------------- | ----------- | ----: | ----------: | --------: |
| 전체 100질문  | BM25        | 0.530 |       0.517 |     0.790 |
| 전체 100질문  | 배치 재정렬 | 0.590 |       0.568 |     0.852 |
| 단어형 50질문 | BM25        | 0.580 |       0.562 |     0.847 |
| 단어형 50질문 | 배치 재정렬 | 0.636 |       0.607 |     0.893 |
| 문장형 50질문 | BM25        | 0.480 |       0.472 |     0.732 |
| 문장형 50질문 | 배치 재정렬 | 0.544 |       0.529 |     0.812 |


전체 P@5는 0.060 상승했고 질문별로 45개 개선·42개 동일·13개 하락했다. 두 방식 모두 문장형 점수가 단어형보다 낮았다. 실행·순위 검증은 98개 통과·2개 실패, 인용 검증은 89개 통과·9개 실패·2개 미평가였다.

인용 조각 ID 방식은 개발 오류 사례 HD01_sentence·HD02_keywords에서 인용 검증이 모두 `fail → pass`로 바뀌었다. 이는 두 오류 사례의 검증이며 전체 검색 성능 비교가 아니다. 개발 과정·실험 해석은 [실험 기록](docs/experiments.md), HT17_sentence의 관련 문서 제외, HT12_keywords의 중복 조회, HT02_sentence의 API 실패 등은 [오류 분석](docs/error_analysis.md)에 정리했다.

## 한계 및 향후 과제

BM25 상위 10개 밖의 문서는 추천할 수 없으며, 부분 관련 문서에 대한 사람과 모델의 기준 차이가 있다. 중복 호출·API 오류·추천 문서별 인용 누락도 남았다. 인용 문구·위치 일치는 답변 전체의 의미적 정확성을 보장하지 않는다.

질문은 원천 특허를 참고해 작성했고 관련도 판정자는 한 명이다. 개발·테스트의 의미·특허 패밀리 중복 검토와 반복 실험이 부족하며, 같은 의도의 두 질문을 독립 표본으로 볼 수 없다. 결과는 단일 실행의 기술 통계로 해석한다.

후속 과제는 후보 확장·질의 재작성, 부분 관련 기준 보완, 중복 호출 방지, API 재시도 규칙, 문서별 근거 연결 강화다. 실제 사용자 질문과 복수 판정자를 확보하고 반복 실험으로 편차를 확인할 필요가 있다. 이 개선들은 미실행 과제이며 현재 점수를 교체하지 않았다.

## 참고 자료

- [Pi coding agent 확장 문서](https://github.com/badlogic/pi-mono/blob/main/packages/coding-agent/docs/extensions.md)
- [Introduction to Information Retrieval — 검색 평가](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html)
- [Introduction to Information Retrieval — pooling](https://nlp.stanford.edu/IR-book/html/htmledition/assessing-relevance-1.html)
