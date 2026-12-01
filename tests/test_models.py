import copy
import unittest
from threadpoolctl import threadpool_limits
from patent_search.models import VectorIndex, SearchAgent, expand
from patent_search.retrieval import BM25


def records():
    return [{"document_id": str(i), "raw": {"invention_title": text, "abstract": text},
             "labels": [{"keyword": "secret"}]} for i, text in enumerate([
        "태양전지 광전 변환 박막", "혈관 노화 유전자 진단", "태양전지 박막 광열화 억제", "이동통신 암호 키"])]


class VectorAndAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = records()
        with threadpool_limits(limits=1):
            cls.index = VectorIndex(cls.data, 2)

    def test_vector_label_isolation_and_oov(self):
        self.assertEqual(self.index.search("secret"), [])
        self.assertEqual(self.index.search("zxqv990011"), [])
        self.assertEqual(self.index.search("혈관 노화", method="tfidf")[0]["document_id"], "1")

    def test_agent_bounded_trace_and_no_label_access(self):
        agent = SearchAgent(self.data, BM25(self.data), self.index, feedback_terms=3)
        hits = agent.search("태양전지 박막 관련 특허를 찾아줘", 2)
        self.assertTrue(hits)
        self.assertEqual(agent.last_trace[0]["action"], "analyze_query")
        calls = [t for t in agent.last_trace if t["action"] == "patent_search.retrieval"]
        self.assertLessEqual(len(calls), 6)
        self.assertEqual(agent.last_trace[-1]["action"], "stop")
        self.assertEqual(agent.search("secret"), [])

    def test_literal_citations_and_determinism(self):
        agent = SearchAgent(self.data, BM25(self.data), self.index)
        first = agent.search("태양전지", 3)
        self.assertEqual(first, agent.search("태양전지", 3))
        for hit in first:
            excerpt = hit["excerpt"]
            raw = self.data[int(hit["document_id"])]["raw"]
            self.assertIn(excerpt["text"], raw[excerpt["field"]])

    def test_expansion_is_general_and_no_mutation(self):
        self.assertIn("전지", expand("배터리 기술을 찾아줘"))
        old = copy.deepcopy(self.data)
        SearchAgent(self.data, BM25(self.data), self.index).search("혈관 노화", 2)
        self.assertEqual(old, self.data)


if __name__ == "__main__":
    unittest.main()
