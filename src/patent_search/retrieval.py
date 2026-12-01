"""Dependency-free BM25 baseline for the prepared patent corpus."""
import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


FIELDS = ("invention_title", "abstract", "claims")


def tokenize(text, mode="mixed"):
    words = re.findall(r"[가-힣]+|[a-z0-9]+", unicodedata.normalize("NFKC", text).lower())
    tokens = ["w:" + w for w in words]
    if mode == "mixed":
        # Within-word Hangul bigrams improve partial matching without a morphological analyzer.
        tokens += ["c:" + w[i:i + 2] for w in words if re.fullmatch(r"[가-힣]+", w)
                   for i in range(len(w) - 1)]
    elif mode != "word":
        raise ValueError("Unknown tokenizer")
    return tokens


def load_corpus(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError("Corpus is empty")
    ids = [r["document_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document IDs")
    return records


class BM25:
    def __init__(self, records, k1=1.2, b=0.75, tokenizer="mixed"):
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("Require finite k1 > 0 and 0 <= b <= 1")
        self.records = records
        self.k1, self.b, self.tokenizer = k1, b, tokenizer
        self.postings = defaultdict(list)
        self.lengths = []
        for index, record in enumerate(records):
            # Dataset keywords, classification labels, and query seeds are excluded.
            text = "\n".join(record["raw"].get(field, "") for field in FIELDS)
            counts = Counter(tokenize(text, tokenizer))
            self.lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((index, count))
        self.average_length = sum(self.lengths) / len(records) if records else 0

    def search(self, query, top_k=5):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores = defaultdict(float)
        n = len(self.records)
        for term in sorted(set(tokenize(query, self.tokenizer))):
            postings = self.postings.get(term, [])
            if not postings:
                continue
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, tf in postings:
                norm = 1 - self.b + self.b * self.lengths[index] / self.average_length
                scores[index] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(scores, key=lambda i: (-scores[i], self.records[i]["document_id"]))[:top_k]
        hits = []
        for rank, index in enumerate(ranked, 1):
            record = self.records[index]
            excerpt = best_excerpt(record["raw"], query, self.tokenizer)
            hits.append({"rank": rank, "document_id": record["document_id"],
                         "title": record["raw"].get("invention_title", ""),
                         "score": scores[index], "excerpt": excerpt,
                         "quality_flags": record.get("quality_flags", [])})
        return hits


def best_excerpt(raw, query, mode):
    terms = set(tokenize(query, mode))
    candidates = []
    for field in FIELDS:
        text = raw.get(field, "")
        # Fixed overlapping windows preserve exact source text; this is no generated explanation.
        for start in range(0, len(text), 140):
            snippet = text[start:start + 280]
            candidates.append((len(terms.intersection(tokenize(snippet, mode))), field, start, snippet))
    if not candidates:
        return {"field": None, "start": 0, "text": ""}
    _, field, start, snippet = max(candidates, key=lambda c: c[0])
    return {"field": field, "start": start, "text": snippet}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus/patents.jsonl"))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--query")
    inputs.add_argument("--queries", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--tokenizer", choices=["word", "mixed"], default="mixed")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.out and args.out.exists():
        parser.error("Output already exists; use a new filename")
    records = load_corpus(args.corpus)
    model = BM25(records, args.k1, args.b, args.tokenizer)
    if args.queries:
        queries = [json.loads(s) for s in args.queries.read_text(encoding="utf-8").splitlines() if s.strip()]
        if not queries or len({q['query_id'] for q in queries}) != len(queries):
            parser.error("Queries must be nonempty with unique query_id values")
    else:
        queries = [{"query_id": "interactive", "text": args.query}]
    results = [{"query_id": q["query_id"], "intent_id": q.get("intent_id"),
                "input_type": q.get("input_type"), "query": q["text"],
                "hits": model.search(q["text"], args.top_k)} for q in queries]
    run = {"method": "bm25", "config": {"k1": args.k1, "b": args.b,
            "tokenizer": args.tokenizer, "top_k": args.top_k, "fields": FIELDS,
            "query_term_frequency": "binary"},
           "corpus_sha256": sha256(args.corpus), "corpus_documents": len(records),
           "queries_sha256": sha256(args.queries) if args.queries else None,
           "evaluation_status": "unjudged; retrieval scores are not relevance probabilities",
           "results": results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {len(results)} queries over {len(records)} documents to {args.out}")
    else:
        print(json.dumps(run, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
