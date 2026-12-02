"""BM25 search preview without a model API."""
import argparse
import json
from pathlib import Path
from patent_search.retrieval import BM25, load_corpus, sha256
from patent_search.settings import BM25_CONFIG, corpus_path


class PatentEngine:
    def __init__(self, corpus, method="bm25_mixed"):
        if method not in ("bm25_word", "bm25_mixed"):
            raise ValueError("Use bm25_word or bm25_mixed")
        self.corpus_sha256 = sha256(corpus)
        self.records = load_corpus(corpus)
        self.documents = {r["document_id"]: r for r in self.records}
        self.method = method
        self.config = {**BM25_CONFIG, "tokenizer": "word" if method == "bm25_word" else "mixed"}
        self.model = BM25(self.records, **self.config)

    def ask(self, question, top_k=5):
        if (not isinstance(question, str) or not question.strip() or len(question.strip()) > 2000
                or type(top_k) is not int or not 1 <= top_k <= 20):
            raise ValueError("질문은 1~2000자, 결과 수는 1~20개여야 합니다.")
        question = question.strip()
        hits = self.model.search(question, top_k)
        citations = [{"document_id": h["document_id"], "title": h["title"],
                      "source_field": h["excerpt"]["field"], "start": h["excerpt"]["start"],
                      "quote": h["excerpt"]["text"]} for h in hits]
        answer = (f"질문과 관련된 특허 후보 {len(hits)}건을 찾았습니다. 아래 원문 발췌를 확인하세요."
                  if hits else "일치하는 특허 후보를 찾지 못했습니다. 대상이나 기술 수단을 바꾸어 질문해 보세요.")
        return {"question": question, "answer": answer, "method": self.method,
                "corpus_documents": len(self.records), "corpus_sha256": self.corpus_sha256,
                "config": self.config, "answer_type": "template_with_literal_evidence_not_llm_generation",
                "hits": hits, "citations": citations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=corpus_path())
    parser.add_argument("--method", choices=["bm25_word", "bm25_mixed"], default="bm25_mixed")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Output exists; use a new filename")
    result = PatentEngine(args.corpus, args.method).ask(args.query, args.top_k)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(args.out)
    else:
        print(text)
