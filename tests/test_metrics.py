import math
import tempfile
import unittest
from pathlib import Path
from patent_search.metrics import metrics, load_qrels


class MetricTests(unittest.TestCase):
    def test_precision_recall_and_graded_order(self):
        grades = {"a": 2, "b": 1, "c": 0, "d": 1}
        result = metrics(["b", "a"], grades, 2)
        self.assertEqual(result["precision@2"], 1)
        self.assertAlmostEqual(result["recall@2"], 2 / 3)
        self.assertAlmostEqual(result["ndcg@2"], (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3)))
        self.assertEqual(metrics(["a", "b"], grades, 2)["ndcg@2"], 1)

    def test_short_empty_and_no_positive(self):
        self.assertEqual(metrics(["a"], {"a": 2}, 5)["precision@5"], 0.2)
        self.assertEqual(metrics([], {"a": 2}, 5)["recall@5"], 0)
        self.assertIsNone(metrics([], {"a": 0}, 5)["ndcg@5"])

    def test_invalid_and_incomplete_judgments(self):
        with self.assertRaises(ValueError):
            metrics(["a", "a"], {"a": 1}, 5)
        with self.assertRaises(ValueError):
            metrics(["z"], {"a": 1}, 5)
        with self.assertRaises(ValueError):
            metrics(["a"], {"a": 3}, 5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qrels.csv"
            path.write_text("intent_id,document_id,relevance\nI,a,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_qrels(path, {"I"}, {"a", "b"})
            path.write_text("intent_id,document_id,relevance\nI,a,\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_qrels(path, {"I"}, {"a"})


if __name__ == "__main__":
    unittest.main()
