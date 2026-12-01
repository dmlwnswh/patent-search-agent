import math
import unittest

from patent_search.retrieval import BM25, best_excerpt, tokenize


def record(identifier, title):
    return {"document_id": identifier, "raw": {"invention_title": title},
            "labels": [{"keyword": "secret", "Stext": "secret"}]}


class SearchTests(unittest.TestCase):
    def test_bm25_matches_hand_calculation(self):
        model = BM25([record("a", "cell cell"), record("b", "solar")], tokenizer="word")
        hit = model.search("cell")[0]
        expected = math.log(2) * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 2 / 1.5))
        self.assertEqual(hit["document_id"], "a")
        self.assertAlmostEqual(hit["score"], expected)

    def test_no_results_and_no_label_leakage(self):
        model = BM25([record("a", "solar cell")])
        self.assertEqual(model.search("secret"), [])
        self.assertEqual(model.search("!!!"), [])

    def test_ties_are_stable_and_query_repetition_is_binary(self):
        model = BM25([record("b", "solar"), record("a", "solar")])
        self.assertEqual([h["document_id"] for h in model.search("solar")], ["a", "b"])
        self.assertEqual(model.search("solar"), model.search("solar solar"))

    def test_korean_partial_matching(self):
        self.assertIn("c:혈관", tokenize("혈관의", "mixed"))
        self.assertEqual(BM25([record("a", "혈관의 노화")], tokenizer="word").search("혈관"), [])
        self.assertEqual(BM25([record("a", "혈관의 노화")]).search("혈관")[0]["document_id"], "a")

    def test_excerpt_is_literal_source_slice(self):
        raw = {"abstract": "가" * 300 + "solar cell"}
        excerpt = best_excerpt(raw, "solar", "word")
        self.assertIn("solar", excerpt["text"])
        self.assertEqual(raw[excerpt["field"]][excerpt["start"]:excerpt["start"] + 280], excerpt["text"])

    def test_invalid_parameters(self):
        for kwargs in ({"k1": 0}, {"b": 1.1}, {"k1": float("nan")}):
            with self.assertRaises(ValueError):
                BM25([record("a", "solar")], **kwargs)
        with self.assertRaises(ValueError):
            BM25([record("a", "solar")]).search("solar", 0)


if __name__ == "__main__":
    unittest.main()
