"""Evaluate ranked retrieval against complete, explicitly scoped relevance judgments."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from patent_search.retrieval import sha256


def metrics(ranked, grades, k):
    if k < 1 or len(ranked) != len(set(ranked)):
        raise ValueError("Positive K and unique ranked document IDs required")
    if any(d not in grades for d in ranked):
        raise ValueError("Retrieved document outside judgment scope")
    if any(not isinstance(g, int) or g not in (0, 1, 2) for g in grades.values()):
        raise ValueError("Relevance grades must be integers 0, 1, 2")
    actual = [grades[d] for d in ranked[:k]]
    relevant = sum(g > 0 for g in grades.values())
    found = sum(g > 0 for g in actual)
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(actual))
    ideal = sum((2 ** g - 1) / math.log2(i + 2)
                for i, g in enumerate(sorted(grades.values(), reverse=True)[:k]))
    return {f"precision@{k}": found / k,
            f"recall@{k}": found / relevant if relevant else None,
            f"ndcg@{k}": dcg / ideal if ideal else None}


def load_qrels(path, intents, document_ids):
    judgments = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            intent, document = row["intent_id"], row["document_id"]
            if intent not in intents:
                continue
            if document not in document_ids:
                raise ValueError(f"Unknown judgment document: {document}")
            if row["relevance"] not in ("0", "1", "2"):
                raise ValueError("Unjudged/invalid relevance; require integers 0, 1, 2")
            if document in judgments[intent]:
                raise ValueError("Duplicate intent/document judgments")
            judgments[intent][document] = int(row["relevance"])
    for intent in intents:
        if set(judgments[intent]) != document_ids:
            raise ValueError(f"Incomplete qrels for {intent}; full scoped corpus judgments required")
    return judgments


def evaluate(run, queries, judgments, cutoffs=(5, 10)):
    expected = {q["query_id"] for q in queries}
    if not expected or len(expected) != len(queries):
        raise ValueError("Require nonempty, unique evaluation queries")
    results = {r["query_id"]: r for r in run["results"]}
    if len(results) != len(run["results"]) or set(results) != expected:
        raise ValueError("Missing, duplicate, or unexpected query results")
    if max(cutoffs) > run["config"]["top_k"]:
        raise ValueError("Run depth is smaller than evaluation cutoff")
    per_query = []
    for query in queries:
        result = results[query["query_id"]]
        if result["query"] != query["text"]:
            raise ValueError("Query text mismatch")
        row = {"query_id": query["query_id"], "intent_id": query["intent_id"],
               "input_type": query["input_type"]}
        ranked = [h["document_id"] for h in result["hits"]]
        for k in cutoffs:
            row.update(metrics(ranked, judgments[query["intent_id"]], k))
        per_query.append(row)
    groups = {}
    for group in ["overall"] + sorted({q["input_type"] for q in queries}):
        rows = per_query if group == "overall" else [r for r in per_query if r["input_type"] == group]
        averages = {"queries": len(rows)}
        for metric in [f"{m}@{k}" for k in cutoffs for m in ("precision", "recall", "ndcg")]:
            values = [r[metric] for r in rows if r[metric] is not None]
            averages[metric] = sum(values) / len(values) if values else None
            averages[metric + "_defined_queries"] = len(values)
        groups[group] = averages
    return {"aggregation": "macro over queries; paired variants stay in the same split",
            "zero_relevant_policy": "precision included; recall and nDCG undefined and excluded with counts",
            "groups": groups, "per_query": per_query}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "queries", "qrels", "corpus", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--judgment-status", choices=["silver_rule", "human_reviewed"], required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output filename")
    run = json.loads(args.run.read_text(encoding="utf-8"))
    if run["corpus_sha256"] != sha256(args.corpus) or run["queries_sha256"] != sha256(args.queries):
        parser.error("Run corpus/query hashes do not match")
    queries = [json.loads(s) for s in args.queries.read_text(encoding="utf-8").splitlines() if s.strip()]
    ids = {json.loads(s)["document_id"] for s in args.corpus.read_text(encoding="utf-8").splitlines() if s.strip()}
    judgments = load_qrels(args.qrels, {q["intent_id"] for q in queries}, ids)
    result = evaluate(run, queries, judgments)
    result.update(judgment_status=args.judgment_status, qrels_sha256=sha256(args.qrels))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
