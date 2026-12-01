# 자연어 질의 기반 특허 검색 에이전트

한국어로 기술을 설명하면 관련 특허와 원문 근거를 찾아주는 NLP 수업 기말 프로젝트. BM25로 후보를 찾고, LLM이 초록·청구항을 검토해 질문의 조건에 맞는 특허를 추천하는 방식이다.

- 직접 구현: BM25 검색기, 원문 조회 도구, 도구 호출·출력 검증 하네스(Harness), 평가 코드, 웹 화면
- 모델 활용: 기존 LLM과 도구 연결, 별도 학습·파인튜닝 없음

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

| 항목 | 동작 및 제약 |
|---|---|
| 허용 도구 | `get_candidates`, `read_patents` |
| 기본 조회 | 후보 목록 1회 + 원문 배치 2회 |
| 호출 한도 | 질문당 최대 4회, 실패 호출 포함 |
| 검색 범위 | BM25 상위 10개 후보 고정, 추가 검색·질의 확장 없음 |
| 원문 제공 | 필드별 최대 600자, `next_start` 기반 다음 구간 조회 |
| 조회 검증 | 모든 후보의 초록·청구항 조회 기록 검사, 필드 전체 독파 여부는 미검사 |

- 하네스 검증: 허용 도구·호출 횟수·후보별 조회 기록·최종 JSON 형식
- 후보 번호 처리: `C01` 등 짧은 번호를 고정 후보표의 실제 특허 ID로 변환
- 인용 검증: 같은 질문에서 조회한 조각 ID 기반 원문 문구·위치 일치 검사
- 결과 보존: 모델의 순위·추천 수 유지, 검색 관련도와 인용 검증 별도 기록

| 모듈 | 역할 |
|---|---|
| `retrieval.py` | 제목·초록·청구항의 BM25 검색 |
| `reranker/` | Pi 확장, 배치 원문 조회, 후보 평가 및 출력 검증 |
| `single_reader/` | 초기 문서별 조회 에이전트 |
| `citation_reader/` | 인용 조각 ID를 선택하는 방식으로 개선한 구현 |
| `evaluation.py`, `metrics.py` | 관련도 판정에 따른 검색 지표 계산 |
| `verify_results.py` | 공개한 결과 파일의 해시 확인 및 점수 재계산 |
| `web.py`, `web_ui.py` | 질문 입력과 검색 결과를 제공하는 로컬 웹 화면 |

## 사용 기술

| 구분 | 기술 및 용도 |
|---|---|
| 언어 | Python 3.11 이상, JavaScript ES Modules |
| LLM | OpenAI `gpt-6-luna`, thinking `low` |
| Agent / Harness | Pi coding agent와 직접 작성한 도구·검증 코드 |
| 검색 | 직접 구현한 BM25, 단어 및 한글 문자 bigram 토큰화 |
| 라이브러리 | NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.7.2: 초기 TF-IDF·LSA 비교 실험 등 |
| 실행 환경 | Windows PowerShell, Docker Desktop, 수업용 Linux 이미지와 Node.js/Pi |
| 검증 | Python `unittest`, Node.js 내장 테스트 러너 |

## 저장소 구조

원본 실험 로그·임시 파일을 제외한 주요 공개 파일:

```text
.
├── src/patent_search/
│   ├── retrieval.py          # BM25 검색
│   ├── reranker/            # 배치 원문 조회·재정렬 하네스
│   ├── single_reader/       # 초기 문서별 조회 방식
│   ├── citation_reader/     # 인용 검증 개선 방식
│   ├── benchmark/           # 고정된 최종 테스트 실행·입력 검증
│   ├── evaluation.py        # 관련도 판정과 결과 비교
│   ├── metrics.py           # 검색 평가 지표
│   ├── verify_results.py    # 저장된 결과 재채점
│   ├── web.py               # 웹 검색 실행
│   └── web_ui.py            # 웹 화면
├── data/
│   ├── queries/             # development.jsonl, test.jsonl
│   └── qrels/               # development.csv, test.csv
├── results/
│   ├── development/         # 개발 실험 4개 조건의 순위
│   ├── test/                # 최종 BM25·에이전트 순위
│   ├── summary.json         # 기준 점수와 검증 집계
│   ├── configuration.json   # 모델·검색·평가 조건
│   ├── dataset_summary.json # 데이터 구성과 작성 기록
│   └── manifest.json        # 공개 자료의 해시와 원본 대응 정보
├── tests/                   # Python 테스트
├── scripts/manage.ps1       # 수업용 Docker 관리
├── docker/healthcheck.py
├── docs/                    # 설계, 평가 결과, 오류 분석
├── reports/project_report.docx
├── pyproject.toml
├── requirements.txt
├── Dockerfile
└── compose.yaml
```

## 설치 및 실행

### 환경 준비

- Python 3.11 이상, PowerShell 기준
- `<저장소-URL>`: 공개 후 실제 GitHub 주소로 교체
- 기존 다운로드 폴더: 프로젝트 루트에서 가상환경 생성·설치부터 실행

```powershell
git clone "<저장소-URL>" patent-search-agent
cd patent-search-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

### 저장된 실험 결과 재채점

```powershell
.\.venv\Scripts\python.exe -m patent_search.verify_results
```

- 재채점 대상: 개발 4개 조건, 테스트 2개 조건
- 원본 특허·모델 연결 불필요
- 파일 해시·기준 점수 일치 시 `"status": "verified"` 및 조건별 지표 출력

### 웹에서 질문하기

- Docker Desktop과 `Dockerfile`에 지정한 수업 이미지에 대한 접근
- 기존 수업용 볼륨 `lecture-nlp-2026-prompt_uos-home`과 Pi 실행 환경
- Pi에 설정된 OpenAI 인증: `compose.yaml`에서 프로젝트 상위 `.pi/subscription`을 컨테이너 `/auth`에 연결
- 원본 코퍼스 `data/corpus/patents.jsonl`

| 설정 | 위치·값 |
|---|---|
| Docker 환경변수 | `compose.yaml`에서 지정, `.env` 로더 미사용 |
| 로컬 코퍼스 경로 | `PATENT_CORPUS` |
| 로컬 Pi 실행 파일 경로 | `PATENT_PI` |
| 인증정보 | 저장소 미포함, 기존 Pi 인증 사용 |

- 실험 코퍼스: 49,787건
- 원본 공개 제외 사유: 정식 배포 URL·재배포 조건 미확인
- 모델 실행 조건: 원본 코퍼스와 수업 환경 별도 준비
- 동일 코퍼스 대조용 SHA-256:

```text
b82a0c0f3751be88cc36ca5cc646971e6739dab6eda273a6692b4d45eb99d6d6
```

수업 환경에서 웹 실행:

```powershell
docker compose build patent
docker compose run --rm -d --name patent-search-web -p 127.0.0.1:8766:8765 patent -m patent_search.web --host 0.0.0.0
```

[로컬 검색 화면](http://127.0.0.1:8766)의 질문 입력 예시:

```text
해양구조물의 오일 채취장비에 바닷물과 청수를 자동으로 바꿔가며
공급하고 싶은데, 이런 급수 제어 시스템이 있을까?
```

- 출력: 최대 5개의 특허 ID·제목, 관련 조건 설명, 원문 인용·검증 상태
- 위 질문의 저장된 최종 테스트 결과: `kr20130065839a` 1건, 새 실행 시 결과 변동 가능
- 답변·조회 로그·검증 결과 저장 위치: `runs/interactive/`

종료:

```powershell
docker stop patent-search-web
```

### 개발 실험 다시 실행하기

- 실행 조건: 원본 코퍼스와 Pi/OpenAI 연결이 준비된 수업 컨테이너
- 실행 순서: 후보 생성 → 모델 실행 → 채점
- 출력 경로: 기존에 없는 경로 사용

```powershell
docker compose run --rm patent -m patent_search.retrieval --corpus data/corpus/patents.jsonl --queries data/queries/development.jsonl --top-k 10 --out runs/readme_dev_candidates.json

docker compose run --rm patent -m patent_search.reranker.runner --corpus data/corpus/patents.jsonl --candidates runs/readme_dev_candidates.json --candidate-queries data/queries/development.jsonl --queries data/queries/development.jsonl --output runs/readme_dev_reranker --provider openai --model gpt-6-luna --thinking low --tool-budget 4

docker compose run --rm patent -m patent_search.evaluation --run runs/readme_dev_reranker/results.json --queries data/queries/development.jsonl --qrels data/qrels/development.csv --corpus data/corpus/patents.jsonl --out runs/readme_dev_metrics.json
```

- 마지막 채점 명령의 지표: P@5·DCG@5
- 미판정 문서 반환 시 채점 보류
- 풀 Recall·nDCG를 포함한 공개 결과 재채점: `verify_results`
- `benchmark/` 최종 테스트 재실행: 당시 고정 설정·비공개 원본 자료 추가 필요

## 평가데이터

- 구축 목적: 짧은 키워드 입력과 기술 조건을 풀어 쓴 문장 입력의 검색 성능 비교
- **50개 사례 목록:** [질문·정답 HTML](docs/evaluation_cases_50.html) · [50행 CSV](data/evaluation_cases_50.csv)
- 열람용 목록 구성: HT01~HT50의 단어형·문장형 질문과 관련 특허 등급을 의도별로 정리
- 열람용 파일 공개 상태: 로컬 보관, 현재 `.gitignore`의 공개 대상에서 제외
- 공개 평가 원본: `data/queries/test.jsonl`, `data/qrels/test.csv`

| 구분 | 검색 의도 | 질문 | 관련도 판정 쌍 |
|---|---:|---:|---:|
| 개발 | 10 | 20 | 182 |
| 최종 테스트 | 50 | 100 | 830 |

- 최종 테스트 구성: **직접 작성한 검색 의도 50개 × 단어형·문장형 2종 = 100질문**
- 분석 단위: 같은 의도의 두 질문을 한 쌍으로 취급, 독립된 100개 사례로 해석 불가

작성 과정:

1. 스크립트 기반 기술 분류별 참고 특허 선정·작성 양식 준비
2. 원천 특허를 읽고 검색 의도·단어형·문장형 질문 직접 작성·수정
3. AI 예비 검토에서 지적한 질문 쌍의 의미 차이 검토 및 작성자의 조건 조정
4. JSONL 변환 및 개발·테스트 분리

- 초기 AI 작성 질문·자동 관련도 판정: 구현 점검용, 최종 평가에서 제외
- 작성 기록: [dataset_summary.json](results/dataset_summary.json)

질문: `data/queries/`의 JSONL. `test.jsonl` 예시:

```json
{"query_id":"HT01_keywords","intent_id":"HT01","split":"test","input_type":"keywords","text":"해양구조물 오일 채취장비 해수 청수 자동 전환 공급 시스템","author":"UIJUN"}
```

정답: `data/qrels/`의 CSV (`intent_id,document_id,relevance,reviewer`). 같은 `intent_id`의 두 질문에 공통 판정 적용.

| 등급 | 판정 기준 |
|---|---|
| 2 | 질문의 대상·문제와 핵심 기술 수단이 모두 관련됨 |
| 1 | 일부 핵심 기술 요소는 관련되지만 주요 조건 전체를 만족하지 않음 |
| 0 | 핵심 조건과 무관함 |

- 판정 풀: 의도별 두 질문의 BM25 상위 10개 합집합 + 기존 참고 문서
- 테스트 판정: 기존 50쌍 + 원문을 직접 읽고 추가 판정한 780쌍 = 총 830쌍
- 등급별 구성: 0점 526쌍, 1점 249쌍, 2점 55쌍
- 공개 CSV: 의도·문서 ID, 등급, 판정자 표기
- 원문 판정 근거: 로컬 보관

## 평가 방법

- **Baseline:** BM25 상위 5개
- **비교 방법:** 같은 BM25 상위 10개에서 원문을 검토해 최대 5개 추천
- **설정 선택:** 개발셋의 문서별 조회·배치 재정렬 비교 후, 최종 테스트 전에 고정

| 항목 | 최종 실험 조건 |
|---|---|
| 검색 대상 | 제목·초록·청구항, 코퍼스 49,787건 |
| BM25 | `k1=1.2`, `b=0.75`, `tokenizer=mixed` |
| 모델 | `openai / gpt-6-luna`, thinking `low` |
| 도구 한도 | 질문당 4회, 실패 호출 포함 |
| 시간 제한 | 질문당 600초, 도구당 300초 |
| 실행 | 테스트 100질문 각 1회, 실패 질문의 선택적 재실행 없음 |

| 평가 항목 | 계산·처리 기준 |
|---|---|
| 주 지표 P@5 | 상위 5칸의 관련 문서 수 / 5, 관련도 1·2를 관련 문서로 취급 |
| 추천 수 부족 | 반환 수와 무관하게 P@5 분모 5 유지 |
| 실행·순위 검증 실패 | 빈 순위·0점으로 평균에 포함 |
| 보조 지표 | 풀 Recall@5·풀 nDCG@5 |
| 풀 지표 범위 | 개발 182쌍·테스트 830쌍 각각의 고정 판정 풀, 전체 코퍼스 전역 지표와 구분 |
| 풀 Recall 분모 | 해당 판정 풀의 관련 문서 수 |
| 풀 nDCG | 해당 풀의 이상적 순위 기준, 이득 `2^등급−1` |
| 집계 | 질문별 지표의 산술 평균 |
| 미판정 문서 | 0점과 구분, 반환된 평가 대상에 포함 시 채점 보류 |

상세 설정: [configuration.json](results/configuration.json). 평가 규칙과 변경 이력: [평가 프로토콜](docs/evaluation_protocol.md).

## 실험 결과

### 개발 실험

| 방법 | 호출 한도 | P@5 | 풀 Recall@5 | 풀 nDCG@5 | 평균 추천 수 |
|---|---:|---:|---:|---:|---:|
| BM25 | — | 0.620 | 0.541 | 0.812 | 5.00 |
| 문서별 조회 | 4 | 0.240 | 0.218 | 0.620 | 1.20 |
| 문서별 조회 | 8 | 0.310 | 0.264 | 0.684 | 1.60 |
| 배치 재정렬 | 4 | 0.690 | 0.570 | 0.889 | 3.85 |

- 초기 문제: 문서별 조회에 따른 추천 수 부족과 낮은 P@5
- 호출 한도 확대의 한계: 8회 조건에서도 평균 추천 수 1.60개
- 배치 조회 적용 결과: 같은 4회 한도에서 추천 수·P@5 동반 개선

### 최종 테스트

| 입력 유형 | 방법 | P@5 | 풀 Recall@5 | 풀 nDCG@5 |
|---|---|---:|---:|---:|
| 전체 100질문 | BM25 | 0.530 | 0.517 | 0.790 |
| 전체 100질문 | 배치 재정렬 | 0.590 | 0.568 | 0.852 |
| 단어형 50질문 | BM25 | 0.580 | 0.562 | 0.847 |
| 단어형 50질문 | 배치 재정렬 | 0.636 | 0.607 | 0.893 |
| 문장형 50질문 | BM25 | 0.480 | 0.472 | 0.732 |
| 문장형 50질문 | 배치 재정렬 | 0.544 | 0.529 | 0.812 |

- 전체 P@5: BM25 대비 0.060 상승
- 질문별 변화: 45개 개선·42개 동일·13개 하락
- 입력 유형 차이: 두 방법 모두 단어형보다 문장형 P@5 저조
- 실행·순위 검증: 통과 98개, 실패 2개
- 인용 검증: 통과 89개, 실패 9개, 실행·조회 실패로 미평가 2개

| 사례 | 확인한 결과와 원인 |
|---|---|
| HD01_sentence, HD02_keywords | 인용 조각 선택 방식 적용 후 두 사례 모두 인용 검증 `fail → pass` |
| HT17_sentence | P@5 `0.8 → 0.2`. 일부 공통 기술 수단이 있어 사람이 1점으로 판정한 후보를 모델이 대상 형질 차이 등으로 0점 처리 |
| HT12_keywords | 후보 목록을 3회 중복 조회해 남은 1회로 5문서만 읽음. 필수 조회 검증 실패로 0점 처리 |
| HT02_sentence | API 504 오류로 최종 답변 생성 실패. 빈 순위·0점으로 포함 |
| HT20_sentence | 추천 5개와 인용 5개를 냈지만 한 추천 문서의 근거가 빠져 인용 검증 실패 |

- 성능 하락: 정상 실행 11질문 모두 추천 수 5개 미만, 그중 10질문에서 부분 관련 문서를 무관으로 판단
- 주요 원인: 사람 판정과 모델 판단 사이의 부분 관련 기준 차이
- 인용 실패: 9개 모두 추천 문서별 근거 연결 누락, 인용 개수와 문서별 근거 완전성 불일치
- 상세 사례: [최종 결과](docs/benchmark_results.md), [오류 분석](docs/error_analysis.md)

## 분석에 따른 개선

| 발견한 문제 | 적용한 변경 | 재평가 결과와 남은 문제 |
|---|---|---|
| 문서별 조회로 호출 한도 소진, 검토·추천 수 부족 | BM25 후보 10개 고정, 최대 5문서씩 배치 조회, 후보 전체 관련도 판단 요구 | 4회 조건의 개발 P@5 `0.240 → 0.690`, 평균 추천 수 `1.20 → 3.85`. 최종 테스트에서 중복 호출로 조회 미완료 1개 발생 |
| 모델이 계산한 인용 시작 위치와 원문 위치 불일치 | 조회 도구의 인용 조각 발급, 모델의 ID 선택, 프로그램의 문구·위치 연결 | 기존 오류 2질문 모두 `fail → pass`, 인용 5개의 문구·위치 일치. 두 사례의 회귀 검증 범위이며 전체 검색 성능 비교와 구분. 최종 테스트에서 인용 누락·미등록 ID 오류 잔존 |
| 개발 실행 중 특허 ID 국가 접두사 복사 오류 | 짧은 후보 번호 출력, 고정표 기반 실제 특허 ID 변환 | 수정한 출력 형식으로 개발 20질문 모두 순위 검증 통과. 잘못된 번호는 추정 보정 없이 실패 기록 |

- 개발 점수 산출: 최종 출력 형식으로 완료한 실행만 사용, 중단한 시도의 답변 혼합 없음
- 개선 효과 해석: 배치 조회·출력 형식 동시 변경 결과, 개별 변경 효과 분리 실험 없음
- 최종 결과 관리: 테스트 분석 후 설정 변경·점수 교체 없이 원래 결과 보존

구현·중단 이력: [배치 재정렬 설계](docs/reranker_design.md). 두 인용 오류 사례의 재검증: [인용 검증 결과](docs/citation_validation.md).

## 한계 및 후속 과제

| 확인된 제약·평가 한계 | 범위 |
|---|---|
| 후보 범위 | BM25 상위 10개 밖의 관련 문서 복구 불가 |
| 인용 검증 | 원문 문구·위치 일치 검사, 설명 전체의 의미적 사실성 보장 없음 |
| 질문·판정 | 코퍼스 참고 질문, 판정자 1명. 실제 사용자 분포·판정자 간 일치도 미검증 |
| 중복·판정 범위 | 개발·테스트 간 의미·특허 패밀리 중복 검토 불충분, 풀 밖의 관련 문서 미판정 |
| 실험 횟수 | 조건별 단일 실행, 반복 실험·통계적 유의성 검정 미실시 |

후속 과제 — 미구현·미검증:

- 중복 도구 호출 방지 및 API 재시도 정책 정의
- 추천 문서별 인용 선택과 부분 관련 기준 점검
- 후보 확장·질의 재작성 실험
- 개발 자료와 새로운 평가 자료를 이용한 효과 검증

## 기여자

| 이름 | 담당 |
|---|---|
| UIJUN | 개발 10의도·테스트 50의도 질문 작성, 단어형·문장형 의미 검토, 원문 기반 관련도 판정 |

## 참고 자료

- [Pi coding agent 확장 문서](https://github.com/badlogic/pi-mono/blob/main/packages/coding-agent/docs/extensions.md): 도구 등록과 이벤트 기반 하네스 구현
- [Introduction to Information Retrieval — 검색 평가](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html): 검색 지표
- [Introduction to Information Retrieval — 관련도 판정과 pooling](https://nlp.stanford.edu/IR-book/html/htmledition/assessing-relevance-1.html): 판정 풀에 따른 평가 범위
- [프로젝트 보고서](reports/project_report.docx)
