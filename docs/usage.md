# 특허 검색 에이전트 사용법

브라우저에서 http://127.0.0.1:8766 에 접속해 찾고 싶은 기술을 입력하고 검색을 누른다. 추천 특허와 검증된 원문 인용을 확인하고, 각 문서의 ‘특허 원문 보기’를 펼쳐 전체 초록·청구항을 읽을 수 있다.

질문에는 대상·목적·핵심 기술 조건을 구체적으로 적는다. 예: “탄소섬유 다발의 크기와 비율을 조절해서 복합재 인장강도를 높이는 랜덤 매트 기술”. 첫 서버 시작은 검색 인덱스 생성 때문에 수 분 걸릴 수 있고, 준비 완료 후 질문당 응답은 보통 약 1분이다. 실제 시간은 모델/API 상태에 따라 달라진다. 질문마다 기존 OpenAI 연결을 사용한다.

이 체험 페이지는 BM25 후보 10개를 배치 재정렬 에이전트가 원문 검토해 최대 5개 추천한다. 관련 후보가 적으면 적게 반환할 수 있다. 인용 검증에 실패한 경우 화면에 알리며, 모델 실행 실패를 BM25 결과로 대체하지 않는다. 새로운 질문에 대한 관련도 점수를 자동으로 확정하지 않는다.

## 실행 환경

공개 저장소에는 원본 특허가 없다. 웹 검색은 로컬의 `data/corpus/patents.jsonl`을 사용하며 `PATENT_CORPUS` 환경 변수 또는 `--corpus`로 다른 경로를 지정할 수 있다. 코퍼스에는 기존 검색기가 읽는 document_id와 원문 필드가 필요하다. 저장 결과 재채점에는 코퍼스나 모델 인증이 필요하지 않다.

Docker Compose는 수업용 `whwang299/lecture/nlp-2026-base:v0.1` 이미지, `lecture-nlp-2026-prompt_uos-home` 외부 볼륨, 별도로 준비한 `../.pi/subscription` 인증 경로를 전제로 한다. 인증 파일은 공개 저장소에 포함하지 않는다. 환경을 준비한 뒤 `docker compose build`로 실행 이미지를 만든다. 이 구성은 빈 PC에서 공개 파일만 받아 전체 검색 실험을 즉시 재현하는 환경은 아니다.

Python 패키지 설치와 코퍼스·Pi 실행 환경을 직접 준비했다면 `python -m patent_search.web --corpus data/corpus/patents.jsonl --port 8766`으로 실행할 수 있다. 기존 `python -m patent_search.web_ui`는 초기 검색 비교용 웹 진입점이다.

## 실행·종료

프로젝트 폴더의 PowerShell에서 실행한다. 같은 이름의 체험 컨테이너가 이미 켜져 있다면 브라우저로 바로 접속한다.

```powershell
docker compose run --rm -d --name patent-search-web -p 127.0.0.1:8766:8765 patent -m patent_search.web --host 0.0.0.0
```

종료:

```powershell
docker stop patent-search-web
```

노트북과 Docker가 실행 중이어야 접속할 수 있다. 질문·후보·원문 조회·모델 답변·검증 결과는 `runs/interactive/`의 질문별 새 폴더에 저장한다. 최종 테스트 파일과 점수는 수정하지 않는다.
