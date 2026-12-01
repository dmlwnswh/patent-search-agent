"""Create a report from measured experiment files; never invent human gold results."""
import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from patent_search.retrieval import sha256


LABELS = {"bm25_word": "BM25 · 단어", "bm25_mixed": "BM25 · 단어+한글 조각",
          "tfidf": "TF-IDF 코사인", "lsa": "LSA 벡터", "patent_search.baseline": "규칙 기반 검색 에이전트"}


def build(run_dir, benchmark, output):
    if output.exists():
        raise ValueError("Use a new report directory")
    output.mkdir(parents=True)
    with (run_dir / "summary_silver.csv").open(encoding="utf-8-sig", newline="") as f:
        summary = list(csv.DictReader(f))
    selected = json.loads((run_dir / "selection_frozen_before_test.json").read_text(encoding="utf-8"))
    specs = json.loads((benchmark / "intent_specs.json").read_text(encoding="utf-8"))
    topics = {s["intent_id"]: s["topic"] for s in specs}
    measured = {}
    runs = {}
    for method, choice in selected["methods"].items():
        name = "test_" + choice["name"]
        measured[method] = json.loads((run_dir / (name + "_metrics.json")).read_text(encoding="utf-8"))
        runs[method] = json.loads((run_dir / (name + ".json")).read_text(encoding="utf-8"))
    agent = {r["query_id"]: r for r in measured["patent_search.baseline"]["per_query"]}
    baseline = {r["query_id"]: r for r in measured["bm25_mixed"]["per_query"]}
    diffs = []
    grouped = defaultdict(list)
    for query_id, row in agent.items():
        delta = row["ndcg@5"] - baseline[query_id]["ndcg@5"]
        grouped[row["intent_id"]].append(delta)
        diffs.append({"query_id": query_id, "topic": topics[row["intent_id"]],
                      "input_type": row["input_type"], "agent_ndcg@5": row["ndcg@5"],
                      "bm25_mixed_ndcg@5": baseline[query_id]["ndcg@5"], "delta": delta})
    intent_deltas = np.array([sum(v) / len(v) for v in grouped.values()])
    rng = np.random.default_rng(20261129)
    boot = rng.choice(intent_deltas, size=(10000, len(intent_deltas)), replace=True).mean(axis=1)
    interval = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
    delta_mean = float(intent_deltas.mean())
    trace_stats = {}
    for method in ("patent_search.baseline",):
        rows = runs[method]["results"]
        trace_stats[method] = {"queries": len(rows),
            "queries_with_second_round": sum(any(t.get("round") == 2 for t in r["trace"]) for r in rows),
            "mean_query_ms": sum(r["latency_ms"] for r in rows) / len(rows)}
    analysis = {"judgment_status": "silver_rule_not_human_gold", "agent_minus_bm25_mixed_ndcg5": delta_mean,
        "paired_intent_bootstrap_95pct": interval, "independent_intents": len(intent_deltas),
        "bootstrap_samples": 10000, "trace_statistics": trace_stats,
        "per_query_differences": sorted(diffs, key=lambda d: d["delta"])}
    (output / "analysis_silver.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics_table = "| 방법 | Precision@5 | Recall@5 | nDCG@5 | nDCG@10 | 평균 질의 시간(ms) |\n|---|---:|---:|---:|---:|---:|\n"
    html_rows = []
    for method in ("bm25_word", "bm25_mixed", "tfidf", "lsa", "patent_search.baseline"):
        metrics = measured[method]["groups"]["overall"]
        latency = sum(r["latency_ms"] for r in runs[method]["results"]) / len(runs[method]["results"])
        values = [metrics[k] for k in ("precision@5", "recall@5", "ndcg@5", "ndcg@10")]
        metrics_table += "| " + LABELS[method] + " | " + " | ".join(f"{v:.4f}" for v in values) + f" | {latency:.1f} |\n"
        html_rows.append("<tr><th>" + LABELS[method] + "</th>" + "".join(f"<td>{v:.4f}</td>" for v in values) + f"<td>{latency:.1f}</td></tr>")
    input_table = "| 방법 | 단어형 nDCG@5 | 문장형 nDCG@5 |\n|---|---:|---:|\n"
    for method in LABELS:
        groups = measured[method]["groups"]
        input_table += f"| {LABELS[method]} | {groups['keywords']['ndcg@5']:.4f} | {groups['sentence']['ndcg@5']:.4f} |\n"
    choices = "\n".join(f"- {LABELS[m]}: `{json.dumps(c['config'], ensure_ascii=False)}`" for m, c in selected["methods"].items())
    comparisons = []
    for row in sorted(diffs, key=lambda d: d["delta"])[:3] + sorted(diffs, key=lambda d: d["delta"], reverse=True)[:3]:
        comparisons.append(f"| {row['query_id']} | {row['topic']} | {row['bm25_mixed_ndcg@5']:.4f} | {row['agent_ndcg@5']:.4f} | {row['delta']:+.4f} |")
    details = "| 질의 | 주제 | BM25 조합 | Agent | 차이 |\n|---|---|---:|---:|---:|\n" + "\n".join(comparisons)
    improvement = f"{delta_mean:+.4f} (95% 의도별 paired bootstrap 구간 {interval[0]:+.4f}~{interval[1]:+.4f})"
    conclusion = ("구간에 0이 포함되므로 개선이 일관적이라고 결론 내릴 수 없다."
                  if interval[0] <= 0 <= interval[1] else "이 구간은 자동 규칙으로 만든 평가셋 안에서의 차이만 설명한다.")
    report = f"""# 자연어 기반 유사 특허 검색 실험 결과

작성일: 2026-11-29. **모든 아래 성능 수치는 자동 어휘 규칙 기반 SILVER 판정이다. 사람이 검토한 정답셋의 최종 성능이 아니다.**

## 실험 범위

국가중점기술 대응 특허 데이터의 Validation ZIP 120개에서 각각 최대 10건을 선택했다. 중복 documentId를 합쳐 1,197건을 검색한다. 제목·초록·청구항만 검색에 사용하며 기술 분류·키워드·질문 작성 참고 ID·관련도 판정은 검색기에 전달하지 않는다. 특허 패밀리/의미상 중복은 제거하지 않았다.

AI 작성 개발 질의 10개 의도 × 2개 표현 = 20개, 테스트 질의도 별도 의도 10개 × 2개 표현 = 20개다. 개발/테스트 사이 의도 ID와 참고 문서 ID가 겹치지 않는다. 질문이 실제 코퍼스 내용을 보고 작성되어 검색하기 쉬울 수 있으며 실제 사용자 질문의 대표 표본은 아니다.

## 관련도와 평가 방법

각 의도의 대상·수단·목적에 해당하는 어휘 그룹 3개를 제목·초록에서 검사한다. 모두 일치하면 2점, 첫 그룹과 다른 그룹 하나 이상이 일치하면 1점, 그 외는 0점이다. 전체 23,940개 의도/문서 쌍을 자동 판정했으므로 미판정을 0으로 간주한 결과는 아니다. 그러나 어휘로 의미를 대신하는 편향과 오판정이 존재하며 실제 관련 특허의 완전한 정답은 아니다.

Precision@K와 Recall@K는 1점 이상을 관련으로 처리한다. Precision은 반환 수가 부족해도 K로 나눈다. nDCG는 gain=2^grade−1, discount=log2(rank+1)을 사용한다. K=5와 10을 모두 산출하고 질의별 macro 평균을 구한다. 관련 특허가 0건인 의도는 Recall/nDCG를 undefined로 처리하고 평균에서 제외하며 개수를 기록한다. 현 SILVER 의도는 모두 관련 문서가 있다. 관련 문서가 1건뿐인 의도에서는 완벽한 검색이어도 Precision@5 상한이 0.2다.

## 비교 방법

- BM25 단어: 한글 어절 및 영문·숫자 토큰. 형태소 분석기는 사용하지 않는다.
- BM25 조합: 단어 토큰과 어절 내부 한글 2글자 조각을 함께 사용한다.
- TF-IDF 코사인: 같은 조합 토큰의 TF-IDF 벡터 유사도다.
- LSA: TF-IDF를 SVD로 축소한 벡터의 코사인 유사도다. 사전학습 신경망 임베딩과 다르다.
- 규칙 기반 에이전트: 질의 정리·일반 동의어 확장 → BM25/TF-IDF/LSA 검색 → RRF 순위 결합 → 상위 문서 공통어 검토 → 최대 1회 추가 검색. 매 행동과 중단 이유를 저장한다. LLM은 호출하지 않는다. 답변은 결과 안내 문구와 실제 원문 발췌다.

## 파라미터 선택

BM25: k1={{0.6,1.2,1.8}}, b={{0.25,0.75,1.0}}, 토큰화 2종으로 18개 설정을 비교했다. LSA 차원={{64,128,256}}, TF-IDF 1개, 에이전트 피드백 어휘 수={{0,3,5}}를 비교했다. 개발 25회 + 선택된 5개 방법의 테스트 5회 = 총 30회 실행했다.

개발 SILVER nDCG@5로 선택하고 동률이면 Recall@5, Precision@5, 열거 순서로 결정했다. 선택 파일 `selection_frozen_before_test.json`을 테스트 실행 전에 저장했다. 테스트 결과를 보고 설정을 다시 선택하지 않았다. 벡터의 비지도 학습은 검색 대상 문서 전체를 이용하며 질의·정답은 학습하지 않는다.

{choices}

## 테스트 결과 — 자동 SILVER 판정

{metrics_table}

시간은 로컬 CPU 1스레드에서 인덱스 구성 시간을 제외한 질의 처리 평균이다. 통제된 성능 벤치마크가 아니며 캐시·실행 순서의 영향을 받을 수 있다.

## 입력 방식 비교 — 자동 SILVER 판정

{input_table}

## 변화가 큰 사례

{details}

정성 검토 시 실제 관련성이 개선되었는지는 원문과 함께 재판정해야 한다. 위 차이는 자동 어휘 규칙에 대한 점수 차이다.

## 결과 해석

에이전트와 BM25 조합의 nDCG@5 차이는 {improvement}다. {conclusion} 같은 의도의 단어·문장 표현을 독립 표본으로 취급하지 않고 10개 의도를 재표집했다. 자동 판정에 대한 구간이므로 실제 특허 검색 성능의 유의성 근거로 사용할 수 없다.

에이전트 테스트 20개 질의 중 {trace_stats['patent_search.baseline']['queries_with_second_round']}개에서 두 번째 검색 라운드를 실행했다. 모든 질의가 재검색되었다고 주장하지 않는다. 어휘 확장이 의도와 다른 문서를 끌어오는 query drift가 가능하며 복수 검색 도구 호출로 지연도 증가한다.

## 미완료인 최종 검증

사람이 작성·검토한 별도 테스트 질의와 관련도 정답셋의 최종 성능은 **미측정**이다. `human_qrels_template.csv`는 빈칸을 유지했고 SILVER 값을 사람 정답으로 복사하지 않았다. 실제 발표·제출에서 위 표를 사람 정답셋 성능으로 표기해서는 안 된다. 사전학습 임베딩/LLM 기반 에이전트는 이 버전에서 실행하지 않았다.

## 참고 연구·서비스

- PatentMatch: https://arxiv.org/abs/2012.13919
- 특허 NLP 서베이: https://link.springer.com/article/10.1007/s10462-025-11168-z
- Patsnap Novelty Search: https://help.patsnap.com/hc/en-us/articles/38547096847645-Novelty-Search
- IPRally Novelty Search Agent: https://help.iprally.com/en/articles/14302296-novelty-search-agent

자연어 특허 검색 자체의 신규성을 주장하지 않는다. 본 구현은 수업 프로젝트용 검색 비교와 재현 가능한 평가 절차에 초점을 둔다.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    cards = "".join(f"<p><strong>{html.escape(LABELS[m])}</strong><code>{html.escape(json.dumps(c['config'], ensure_ascii=False))}</code></p>" for m,c in selected['methods'].items())
    cases = "".join(f"<tr><td>{r['query_id']}</td><td>{html.escape(r['topic'])}</td><td>{r['bm25_mixed_ndcg@5']:.4f}</td><td>{r['agent_ndcg@5']:.4f}</td><td>{r['delta']:+.4f}</td></tr>" for r in sorted(diffs,key=lambda d:d['delta']))
    page = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>특허 검색 실험 보고서</title>
<style>body{{max-width:1150px;margin:40px auto;padding:0 20px;font:16px/1.8 'Malgun Gothic',system-ui;color:#203047;background:#f7f9fc}}h1{{font-size:32px}}h2{{margin-top:36px}}table{{border-collapse:collapse;background:white;width:100%;font-size:14px}}td,th{{padding:10px;border-bottom:1px solid #dae2eb;text-align:right}}th:first-child,td:first-child{{text-align:left}}.notice{{background:#fff0d6;border-left:5px solid #bf6a00;padding:18px}}code{{display:block;white-space:pre-wrap;overflow-wrap:anywhere;background:#edf1f6;padding:8px;font-size:13px}}a{{color:#135c9e}}details{{border-top:1px solid #ccd7e3;padding:12px 0}}pre{{white-space:pre-wrap;font:14px/1.9 'Malgun Gothic',system-ui}}</style>
<h1>자연어 기반 유사 특허 검색</h1><p>2026-11-29 · 특허 1,197건 · 개발 질의 20개 / 테스트 질의 20개</p>
<div class="notice"><strong>임시 평가: 모든 지표는 자동 어휘 규칙(SILVER) 기반입니다.</strong><br>사람이 검토한 정답셋의 최종 성능은 미측정입니다. LSA는 사전학습 신경망 임베딩이 아니며, 에이전트는 LLM 없이 규칙으로 동작합니다.</div>
<h2>테스트 결과 — 자동 SILVER 판정</h2><table><tr><th>방법</th><th>Precision@5</th><th>Recall@5</th><th>nDCG@5</th><th>nDCG@10</th><th>평균 ms</th></tr>{''.join(html_rows)}</table>
<p>에이전트 − BM25 조합의 nDCG@5: {html.escape(improvement)}. {html.escape(conclusion)}</p>
<h2>선택된 설정</h2>{cards}<h2>질의별 변화</h2><table><tr><th>질의</th><th>주제</th><th>BM25 조합</th><th>Agent</th><th>차이</th></tr>{cases}</table>
<details><summary>실험 설계·한계·전체 분석</summary><pre>{html.escape(report)}</pre></details>
<p><a href="report.md">전체 보고서</a> · <a href="analysis_silver.json">분석 JSON</a></p></html>"""
    (output / "index.html").write_text(page, encoding="utf-8")
    files = [p for p in run_dir.iterdir() if p.is_file()]
    provenance = {"run_files": {p.name: sha256(p) for p in files},
                  "source_files": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
                  "human_gold_results": None, "judgment_status": "silver_rule_not_human_gold"}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Saved report to {output}; agent delta={delta_mean:+.4f}, interval={interval}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/patent_experiment_v01"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/patent_search_benchmark_v01"))
    parser.add_argument("--output", type=Path, default=Path("docs/patent_search_results_v01"))
    args = parser.parse_args()
    build(args.runs, args.benchmark, args.output)
