"""JSON bridge for Pi tools. Does not use relevance labels or reference answers."""
import argparse
import json
import sys
from pathlib import Path
from functools import lru_cache

from patent_search.retrieval import BM25, FIELDS, load_corpus, sha256
from patent_search.settings import corpus_path, BM25_CONFIG

ROOT = Path(__file__).resolve().parents[2]
CORPUS = corpus_path()


@lru_cache(maxsize=1)
def corpus_records(corpus):
    return load_corpus(corpus)


@lru_cache(maxsize=1)
def indexed_corpus(corpus):
    return BM25(corpus_records(corpus), **BM25_CONFIG)


def dispatch(action, params, corpus=CORPUS):
    records = corpus_records(corpus)
    if action == "patent_search.retrieval":
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 2000:
            raise ValueError("query must contain 1..2000 characters")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("top_k must be an integer in 1..10")
        return {"corpus_sha256": sha256(corpus), "corpus_documents": len(records),
                "method": "bm25_mixed", "config": BM25_CONFIG, "query": query,
                "hits": indexed_corpus(corpus).search(query, top_k)}
    if action == "read":
        document_id = params.get("document_id")
        field = params.get("field", "abstract")
        start = params.get("start", 0)
        if field not in FIELDS or type(start) is not int or start < 0:
            raise ValueError("Invalid field or start offset")
        record = next((r for r in records if r["document_id"] == document_id), None)
        if record is None:
            raise ValueError("Unknown document_id")
        source = record["raw"].get(field, "")
        if start > len(source):
            raise ValueError("start exceeds source length")
        text = source[start:start + 2000]
        return {"document_id": document_id, "field": field, "start": start,
                "text": text, "source_length": len(source),
                "next_start": start + len(text) if start + len(text) < len(source) else None}
    raise ValueError("Unknown action")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["patent_search.retrieval", "read"])
    parser.add_argument("params", help="JSON tool arguments")
    args = parser.parse_args()
    try:
        print(json.dumps(dispatch(args.action, json.loads(args.params)), ensure_ascii=False))
    except (ValueError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
