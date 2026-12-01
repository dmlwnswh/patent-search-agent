"""Export literal search results and an unjudged, deduplicated candidate review sheet."""
import argparse
import csv
import html
import json
from pathlib import Path


def export(corpus_path, run_paths, output):
    records = {r["document_id"]: r for r in
               (json.loads(s) for s in corpus_path.read_text(encoding="utf-8").splitlines())}
    candidates = {}
    sections = []
    for run_path in run_paths:
        run = json.loads(run_path.read_text(encoding="utf-8"))
        sections.append(f"<h2>{html.escape(run_path.name)}</h2><pre>{html.escape(json.dumps(run['config'], ensure_ascii=False))}</pre>")
        for result in run["results"]:
            items = []
            for hit in result["hits"]:
                key = (result["intent_id"], hit["document_id"])
                raw = records[hit["document_id"]]["raw"]
                if key not in candidates:
                    candidates[key] = {"intent_id": key[0], "document_id": key[1],
                        "title": raw.get("invention_title", ""), "abstract": raw.get("abstract", ""),
                        "claims": raw.get("claims", ""), "retrieved_by": [],
                        "relevance": "", "rationale": "", "reviewer": ""}
                candidates[key]["retrieved_by"].append(f"{run_path.name}:{result['query_id']}:{hit['rank']}")
                excerpt = hit["excerpt"]
                items.append(f"<li><b>{html.escape(hit['title'])}</b> <code>{html.escape(hit['document_id'])}</code>"
                             f"<p>BM25 점수 {hit['score']:.4f} · 원문 필드 {html.escape(excerpt['field'] or '')}</p>"
                             f"<blockquote>{html.escape(excerpt['text'])}</blockquote></li>")
            sections.append(f"<details><summary>{html.escape(result['query_id'])} — {html.escape(result['query'])}</summary>"
                            f"<ol>{''.join(items) or '<p>검색 결과 없음</p>'}</ol></details>")
    output.mkdir(parents=True, exist_ok=True)
    columns = ["intent_id", "document_id", "title", "abstract", "claims", "retrieved_by",
               "relevance", "rationale", "reviewer"]
    with (output / "candidate_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for key in sorted(candidates):
            row = dict(candidates[key])
            row["retrieved_by"] = " | ".join(row["retrieved_by"])
            writer.writerow(row)
    document = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>특허 검색 개발 결과</title>
<style>body{max-width:1100px;margin:32px auto;padding:0 20px;font:16px/1.7 system-ui;color:#182431}
details{border:1px solid #ccd5df;padding:12px;margin:12px 0}summary{cursor:pointer;font-weight:600}
blockquote{background:#f3f6fa;padding:12px;white-space:pre-wrap}code,pre{overflow-wrap:anywhere;white-space:pre-wrap}</style>
<h1>특허 검색 개발 결과</h1><p>개발용 AI 작성 질의 10개 의도 × 단어형·문장형 = 20개.
정답 판정 전 결과이며 BM25 점수는 관련성 확률이 아닙니다. 발췌는 원문의 연속 구간으로 자동 설명이 아닙니다.</p>
<p>각 항목을 펼치면 상위 5개 결과를 확인할 수 있습니다. candidate_review.csv는 두 검색 조건의 후보 합집합이며
relevance는 모두 빈칸입니다. 0/1/2로 검토하되, 후보만 판정한 결과로 전체 Recall을 계산할 수 없습니다.</p>"""
    (output / "results.html").write_text(document + "".join(sections) + "</html>", encoding="utf-8")
    print(f"Exported {len(candidates)} unjudged intent/document pairs to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus/patents.jsonl"))
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/review_forms"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use a new directory")
    export(args.corpus, args.runs, args.output)
