"""Tune only on dev; freeze selections; evaluate selected methods on held-out intent drafts."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import csv
import json
import platform
import time
from pathlib import Path
import numpy
import scipy
import sklearn
from threadpoolctl import threadpool_limits
from patent_search.retrieval import BM25, load_corpus, sha256
from patent_search.models import VectorIndex, SearchAgent, execute
from patent_search.metrics import evaluate, load_qrels


def read_queries(path):
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(rows) != len({q["query_id"] for q in rows}):
        raise ValueError("Duplicate queries")
    return rows


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run(corpus_path, benchmark, output):
    if output.exists():
        raise ValueError("Use a new output directory to preserve previous experiments")
    output.mkdir(parents=True)
    records = load_corpus(corpus_path)
    ids = {r["document_id"] for r in records}
    manifest = json.loads((benchmark / "manifest.json").read_text(encoding="utf-8"))
    if sha256(corpus_path) != manifest["corpus_sha256"]:
        raise ValueError("Corpus differs from frozen benchmark")
    for filename, digest in manifest["hashes"].items():
        if sha256(benchmark / filename) != digest:
            raise ValueError(f"Benchmark changed: {filename}")
    dev_path = benchmark / "dev_queries.jsonl"
    test_path = benchmark / "test_queries.jsonl"
    dev = read_queries(dev_path)
    qrels_path = benchmark / "silver_qrels.csv"
    judgments = load_qrels(qrels_path, {q["intent_id"] for q in dev}, ids)
    corpus_hash = sha256(corpus_path)
    dev_hash = sha256(dev_path)
    rows, selected, models = [], {}, {}

    def trial(family, name, model, config, queries=dev, split="development", qrels=judgments):
        start = time.perf_counter()
        method = "patent_search.baseline" if family == "patent_search.baseline" else family
        results = execute(model, queries, method, 10)
        result = {"method": family, "config": {**config, "top_k": 10},
                  "corpus_sha256": corpus_hash, "corpus_documents": len(records),
                  "queries_sha256": dev_hash if split == "development" else sha256(test_path),
                  "judgment_status": "silver_rule_not_human_gold", "results": results}
        metrics = evaluate(result, queries, qrels)
        metrics.update(judgment_status="silver_rule_not_human_gold", qrels_sha256=sha256(qrels_path))
        run_name = f"{split}_{name}"
        write_json(output / (run_name + ".json"), result)
        write_json(output / (run_name + "_metrics.json"), metrics)
        overall = metrics["groups"]["overall"]
        row = {"split": split, "method": family, "name": name,
               "config": json.dumps(config, ensure_ascii=False),
               **{k: v for k, v in overall.items() if not k.endswith("_defined_queries")},
               "mean_query_ms": sum(r["latency_ms"] for r in results) / len(results),
               "run_file": run_name + ".json"}
        rows.append(row)
        print(f"{run_name}: SILVER nDCG@5={overall['ndcg@5']:.4f}, {time.perf_counter()-start:.2f}s", flush=True)
        score = (overall["ndcg@5"], overall["recall@5"], overall["precision@5"])
        if split == "development" and (family not in selected or score > selected[family]["score"]):
            selected[family] = {"name": name, "config": config, "score": score,
                                "dev_run": run_name + ".json"}
            models[family] = model
        return result, metrics

    for tokenizer in ("word", "mixed"):
        for k1 in (0.6, 1.2, 1.8):
            for b in (0.25, 0.75, 1.0):
                config = {"k1": k1, "b": b, "tokenizer": tokenizer}
                model = BM25(records, **config)
                trial("bm25_" + tokenizer, f"bm25_{tokenizer}_k{k1}_b{b}", model, config)
    vectors = {}
    for dim in (64, 128, 256):
        start = time.perf_counter()
        vector = VectorIndex(records, dim)
        vectors[dim] = vector
        print(f"Fitted LSA dimensions={dim} in {time.perf_counter()-start:.2f}s", flush=True)
        trial("lsa", f"lsa_d{dim}", vector, {"dimensions": dim, "max_features": 40000,
              "tokenizer": "mixed", "random_state": 20261129})

    class TfidfSearch:
        def __init__(self, index):
            self.index = index
        def search(self, query, top_k):
            return self.index.search(query, top_k, "tfidf")
    vector = models["lsa"]
    trial("tfidf", "tfidf", TfidfSearch(vector), {"tokenizer": "mixed", "max_features": 40000})
    for count in (0, 3, 5):
        model = SearchAgent(records, models["bm25_mixed"], vector, feedback_terms=count)
        trial("patent_search.baseline", f"agent_feedback{count}", model,
              {"feedback_terms": count, "max_rounds": 2, "rrf_constant": 60,
               "bm25": selected["bm25_mixed"]["config"], "lsa_dimensions": vector.dimensions,
               "controller": "rules_not_llm"})
    # This file is committed to disk BEFORE test queries/judgments are loaded or scored.
    selection = {"selection_split": "development", "selection_metric": "SILVER macro nDCG@5",
                 "tie_breaks": "Recall@5, Precision@5, then earlier enumerated config",
                 "test_tuning": False, "methods": selected,
                 "corpus_sha256": corpus_hash, "benchmark_sha256": sha256(benchmark / "manifest.json")}
    write_json(output / "selection_frozen_before_test.json", selection)
    test = read_queries(test_path)
    if {q["intent_id"] for q in test} & {q["intent_id"] for q in dev}:
        raise ValueError("Intent leakage between dev and test")
    test_judgments = load_qrels(qrels_path, {q["intent_id"] for q in test}, ids)
    for family in sorted(selected):
        choice = selected[family]
        trial(family, choice["name"], models[family], choice["config"], test, "test", test_judgments)
    with (output / "summary_silver.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write_json(output / "environment.json", {"python": platform.python_version(),
        "numpy": numpy.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "threads": 1, "status": "All metrics use automatic lexical silver judgments, not human gold"})
    print(f"Finished {len(rows)} configurations/split runs; results: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/patent_search_pilot/patents.jsonl"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/patent_search_benchmark_v01"))
    parser.add_argument("--output", type=Path, default=Path("runs/patent_experiment_v01"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.corpus, args.benchmark, args.output)
