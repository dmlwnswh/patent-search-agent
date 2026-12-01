"""Run the selected local patent search method; no model API or credentials required."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from patent_search.retrieval import BM25, load_corpus, sha256
from patent_search.models import VectorIndex, SearchAgent
from patent_search.settings import BM25_CONFIG


class PatentEngine:
    def __init__(self, corpus, selection=None, method="bm25_mixed"):
        if selection is None:
            if method not in ("bm25_word", "bm25_mixed"):
                raise ValueError("A frozen selection is required for historical methods")
            config = {**BM25_CONFIG, "tokenizer": "word" if method == "bm25_word" else "mixed"}
        else:
            frozen = json.loads(selection.read_text(encoding="utf-8"))
            if frozen["corpus_sha256"] != sha256(corpus):
                raise ValueError("Corpus differs from selected experiment")
            config = frozen["methods"][method]["config"]
        self.corpus_sha256 = sha256(corpus)
        self.records = load_corpus(corpus)
        self.documents = {r["document_id"]: r for r in self.records}
        self.method = method
        self.config = config
        config = self.config
        self.vector_method = None
        if method.startswith("bm25"):
            self.model = BM25(self.records, **config)
        elif method in ("lsa", "tfidf"):
            self.model = VectorIndex(self.records, config.get("dimensions", 0))
            self.vector_method = method
        elif method == "patent_search.baseline":
            vectors = VectorIndex(self.records, config["lsa_dimensions"])
            bm25 = BM25(self.records, **config["bm25"])
            self.model = SearchAgent(self.records, bm25, vectors,
                feedback_terms=config["feedback_terms"], max_rounds=config["max_rounds"],
                rrf_constant=config["rrf_constant"])
        else:
            raise ValueError("Unknown method")

    def ask(self, question, top_k=5):
        question = question.strip()
        if not question or len(question) > 2000 or not 1 <= top_k <= 20:
            raise ValueError("질문은 1~2000자, 결과 수는 1~20개여야 합니다.")
        if self.vector_method:
            hits = self.model.search(question, top_k, self.vector_method)
        else:
            hits = self.model.search(question, top_k)
        citations = [{"document_id": h["document_id"], "title": h["title"],
                      "source_field": h["excerpt"]["field"], "start": h["excerpt"]["start"],
                      "quote": h["excerpt"]["text"]} for h in hits]
        answer = (f"질문과 관련된 특허 후보 {len(hits)}건을 찾았습니다. 아래 원문 발췌를 확인하세요."
                  if hits else "일치하는 특허 후보를 찾지 못했습니다. 대상이나 기술 수단을 바꾸어 질문해 보세요.")
        return {"question": question, "answer": answer, "method": self.method,
                "corpus_documents": len(self.records), "corpus_sha256": self.corpus_sha256,
                "config": self.config,
                "answer_type": "template_with_literal_evidence_not_llm_generation",
                "hits": hits, "citations": citations,
                "trace": self.model.last_trace if self.method == "patent_search.baseline" else []}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/patent_search_pilot/patents.jsonl"))
    parser.add_argument("--selection", type=Path, default=Path("runs/patent_experiment_v01/selection_frozen_before_test.json"))
    parser.add_argument("--method", choices=["patent_search.baseline", "bm25_word", "bm25_mixed", "tfidf", "lsa"], default="patent_search.baseline")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Output exists; use a new filename")
    with threadpool_limits(limits=1):
        engine = PatentEngine(args.corpus, args.selection, args.method)
        result = engine.ask(args.query, args.top_k)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(args.out)
    else:
        print(text)
