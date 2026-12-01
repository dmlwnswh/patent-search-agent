# 파일 이름과 버전 관리

현재 공개 코드는 `src/patent_search`, Python 테스트는 `tests`에 둔다. 패키지와 모듈은 소문자 `snake_case`를 사용하고 문서는 내용에 맞는 이름을 사용한다. 폴더와 파일 이름에 작업 날짜나 임시 실험 번호를 넣지 않는다.

| 역할 | 공개 경로 |
|---|---|
| 웹 실행 | `src/patent_search/web.py` |
| 배치 원문 조회와 재정렬 | `src/patent_search/reranker/` |
| 이전 문서별 조회 구현 | `src/patent_search/single_reader/` |
| 인용 검증 개선 구현 | `src/patent_search/citation_reader/` |
| 최종 평가·오류 분석 | `docs/benchmark_results.md`, `docs/error_analysis.md` |
| 제출 보고서 | `reports/project_report.docx` |
| 질문·판정표 | `data/queries/`, `data/qrels/` |
| 공개 결과 | `results/development/`, `results/test/` |

과거 실험 번호와 현재 역할 이름의 대응은 [실험 이력](experiment_history.md)에만 정리한다. 현재 제품·기능 설명에는 역할 이름을 사용하며, 원래 로그 식별자는 재현을 위해 보존한다.

패키지 버전은 `src/patent_search/__init__.py`의 `__version__` 한 곳에서 관리하며 `pyproject.toml`이 읽는다. 초기 개발 버전은 `0.1.0`이다. SemVer의 `MAJOR.MINOR.PATCH` 형태를 따르며 Git 태그와 원격 릴리스는 별도로 만든다. 아직 태그나 공개 릴리스를 만들었다는 뜻은 아니다.

최종 점수의 재계산은 `patent_search.verify_results`, 현재 모델 실행은 `patent_search.web`을 사용한다. `benchmark` 등 연구용 실행기는 원래의 고정 설정·비공개 실행 자료를 요구할 수 있다. 공개한 순위 재계산과 전체 원본 실험 재실행을 구분한다.

기존 `experiments`, `evaluation`, 날짜가 붙은 문서·보고서 및 원본 `runs`는 로컬 보관본으로 남기고 Git에서 제외한다. 이 자료는 당시 해시와 실행 경로를 보존하기 위한 것이며 앞으로 수정할 코드의 기준은 `src`이다.

참고: [Python src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/), [PEP 8 모듈 이름](https://peps.python.org/pep-0008/#package-and-module-names), [Semantic Versioning](https://semver.org/).
