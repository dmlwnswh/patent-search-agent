"""Local vector retrieval and an observable rule-based tool-using search agent."""
import math
import re
import time
from collections import Counter
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from patent_search.retrieval import BM25, FIELDS, best_excerpt, tokenize


# General vocabulary, fixed before held-out execution; no target IDs or relevance labels.
SYNONYMS = [
    ("배터리", "전지"), ("췌장암", "췌암"), ("바이오마커", "바이오 마커"),
    ("영상", "화상"), ("휴대폰", "이동 단말"), ("요금", "과금"),
    ("비밀번호", "패스워드"), ("소포", "소포 엑소좀"),
    ("고정", "체결"), ("재활용", "재이용"), ("잡음", "노이즈"),
    ("먹이", "사료"), ("뼈", "골"), ("이산화탄소", "CO2"),
]
FILLERS = ("특허를", "특허", "기술을", "기술", "찾아줘", "알려줘", "관련된", "관련", "방법을")


def compact(query):
    for text in FILLERS:
        query = query.replace(text, " ")
    return " ".join(query.split())


def expand(query):
    base = compact(query)
    additions = []
    for left, right in SYNONYMS:
        if left in base and right not in base:
            additions.append(right)
        elif right in base and left not in base:
            additions.append(left)
    return base + (" " + " ".join(additions) if additions else "")


def make_hits(records, ranked, scores, query, top_k):
    return [{"rank": rank, "document_id": records[i]["document_id"],
             "title": records[i]["raw"].get("invention_title", ""),
             "score": float(scores[i]),
             "excerpt": best_excerpt(records[i]["raw"], query, "mixed"),
             "quality_flags": records[i].get("quality_flags", [])}
            for rank, i in enumerate(ranked[:top_k], 1)]


class VectorIndex:
    def __init__(self, records, dimensions=128):
        self.records = records
        texts = ["\n".join(r["raw"].get(f, "") for f in FIELDS) for r in records]
        self.vectorizer = TfidfVectorizer(analyzer=lambda t: tokenize(t, "mixed"),
                                          max_features=40000, sublinear_tf=True, norm="l2")
        self.matrix = self.vectorizer.fit_transform(texts)
        self.svd = None
        self.dense = None
        if dimensions:
            dimensions = min(dimensions, self.matrix.shape[0] - 1, self.matrix.shape[1] - 1)
            if dimensions < 1:
                raise ValueError("Too few documents/features for LSA")
            self.svd = TruncatedSVD(n_components=dimensions, random_state=20261129, n_iter=5)
            self.dense = normalize(self.svd.fit_transform(self.matrix))
        self.dimensions = dimensions

    def search(self, query, top_k=5, method="lsa"):
        if top_k < 1 or method not in ("tfidf", "lsa"):
            raise ValueError("Invalid depth or vector method")
        vector = self.vectorizer.transform([query])
        if not vector.nnz:
            return []
        if method == "tfidf":
            scores = (self.matrix @ vector.T).toarray().ravel()
        else:
            if self.svd is None:
                raise ValueError("LSA was not fitted")
            scores = (self.dense @ normalize(self.svd.transform(vector)).T).ravel()
        positive = np.where(scores > 1e-10)[0].tolist()
        ranked = sorted(positive, key=lambda i: (-scores[i], self.records[i]["document_id"]))
        return make_hits(self.records, ranked, scores, query, top_k)


class SearchAgent:
    """Bounded controller: normalize/expand -> retrieve -> inspect -> feedback search -> fuse.

    This controller uses rules and local retrieval tools, not an LLM.
    """
    def __init__(self, records, bm25, vectors, feedback_terms=3, max_rounds=2, rrf_constant=60):
        if max_rounds not in (1, 2) or feedback_terms < 0 or rrf_constant < 1:
            raise ValueError("Invalid agent parameters")
        self.records, self.bm25, self.vectors = records, bm25, vectors
        self.feedback_terms, self.max_rounds, self.rrf_constant = feedback_terms, max_rounds, rrf_constant
        self.lookup = {r["document_id"]: i for i, r in enumerate(records)}
        self.last_trace = []

    def search(self, query, top_k=5):
        self.last_trace = [{"action": "analyze_query", "original": query,
                            "normalized": compact(query), "expanded": expand(query)}]
        rewritten = expand(query)
        depth = max(top_k * 3, 20)
        scores = Counter()
        previous = None
        for round_no in range(1, self.max_rounds + 1):
            lists = {"bm25": self.bm25.search(rewritten, depth),
                     "tfidf": self.vectors.search(rewritten, depth, "tfidf"),
                     "lsa": self.vectors.search(rewritten, depth, "lsa")}
            for name, hits in lists.items():
                self.last_trace.append({"action": "patent_search.retrieval", "round": round_no, "tool": name,
                    "query": rewritten, "top_documents": [h["document_id"] for h in hits[:top_k]]})
                for hit in hits:
                    scores[self.lookup[hit["document_id"]]] += 1 / (self.rrf_constant + hit["rank"])
            ranked = sorted(scores, key=lambda i: (-scores[i], self.records[i]["document_id"]))
            leaders = ranked[:top_k]
            if previous == leaders:
                self.last_trace.append({"action": "stop", "reason": "top_results_stable"})
                break
            previous = leaders
            if round_no == self.max_rounds or not ranked or not self.feedback_terms:
                self.last_trace.append({"action": "stop", "reason": "round_limit_or_no_feedback"})
                break
            # Terms must occur in the first two documents and have some original-query overlap.
            # The feedback budget is fixed and cannot access relevance annotations.
            counts = Counter()
            original_terms = set(tokenize(compact(query), "mixed"))
            existing = set(tokenize(rewritten, "word"))
            for index in ranked[:2]:
                raw = self.records[index]["raw"]
                text = raw.get("invention_title", "") + " " + raw.get("abstract", "")
                if not original_terms.intersection(tokenize(text, "mixed")):
                    continue
                counts.update(set(w for w in tokenize(text, "word")
                                  if len(w[2:]) >= 3 and w not in existing and not re.search(r"한다|것으로|제공|과제|해결|선택도", w)))
            candidates = [t for t, count in counts.items() if count >= 2]
            candidates.sort(key=lambda t: (-math.log(1 + len(self.records) /
                                                       (1 + len(self.bm25.postings.get(t, [])))), t))
            chosen = [t[2:] for t in candidates[:self.feedback_terms]]
            self.last_trace.append({"action": "inspect_results", "feedback_terms": chosen})
            if not chosen:
                self.last_trace.append({"action": "stop", "reason": "no_shared_feedback_terms"})
                break
            rewritten += " " + " ".join(chosen)
        ranked = sorted(scores, key=lambda i: (-scores[i], self.records[i]["document_id"]))
        return make_hits(self.records, ranked, scores, query, top_k)


def execute(model, queries, method, top_k=10):
    results = []
    for query in queries:
        start = time.perf_counter()
        hits = model.search(query["text"], top_k)
        row = {"query_id": query["query_id"], "intent_id": query["intent_id"],
               "input_type": query["input_type"], "query": query["text"], "hits": hits,
               "latency_ms": (time.perf_counter() - start) * 1000}
        if method == "patent_search.baseline":
            row["trace"] = model.last_trace
        results.append(row)
    return results
