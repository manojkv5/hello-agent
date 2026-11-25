import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.rag.hybrid_search import RRF_K
from app.services.rag.multi_query_generator import generate_alternative_queries
from app.services.rag.multi_query_search import fuse_query_lists, search_multi_query
from app.tools.rag_tools import search_knowledge_base


def _llm_returning(content=None, error=None):
    llm = MagicMock()
    if error is not None:
        llm.invoke.side_effect = error
    else:
        llm.invoke.return_value = SimpleNamespace(content=content)
    return llm


def _hit(source, chunk_index, content="text"):
    return {
        "source": source,
        "chunk_index": chunk_index,
        "content": content,
        "metadata": {},
        "similarity": None,
        "distance": None,
    }


class MultiQueryGeneratorTests(unittest.TestCase):
    def test_two_alternative_queries_are_generated(self):
        with patch(
            "app.services.rag.multi_query_generator._llm",
            _llm_returning("collision deductible auto policy\nvehicle collision coverage limit"),
        ):
            result = generate_alternative_queries(
                "What is my collision coverage?",
                "collision coverage auto insurance",
            )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], "collision deductible auto policy")
        self.assertEqual(result[1], "vehicle collision coverage limit")

    def test_duplicate_generated_queries_are_removed(self):
        with patch(
            "app.services.rag.multi_query_generator._llm",
            _llm_returning(
                "collision coverage auto insurance\n"
                "Collision Coverage Auto Insurance\n"
                "vehicle collision limit"
            ),
        ):
            result = generate_alternative_queries(
                "What is my collision coverage?",
                "collision coverage auto insurance",
            )
        self.assertEqual(result, ["vehicle collision limit"])

    def test_llm_failure_falls_back_to_empty_alternatives(self):
        with patch(
            "app.services.rag.multi_query_generator._llm",
            _llm_returning(error=RuntimeError("openai unavailable")),
        ):
            result = generate_alternative_queries(
                "What is my collision coverage?",
                "collision coverage auto insurance",
            )
        self.assertEqual(result, [])


class MultiQuerySearchTests(unittest.TestCase):
    def setUp(self):
        self._rerank_patch = patch(
            "app.services.rag.multi_query_search.is_reranker_enabled",
            return_value=False,
        )
        self._rerank_patch.start()

    def tearDown(self):
        self._rerank_patch.stop()

    def test_all_generated_queries_are_passed_to_hybrid_search(self):
        queries = ["q1", "q2", "q3"]
        with patch(
            "app.services.rag.multi_query_search.search_hybrid",
            return_value=[],
        ) as mock_hybrid:
            search_multi_query(queries)
        self.assertEqual(
            [call.args[0] for call in mock_hybrid.call_args_list],
            queries,
        )

    def test_results_from_multiple_queries_are_merged(self):
        with patch(
            "app.services.rag.multi_query_search.search_hybrid",
            side_effect=[
                [_hit("doc.pdf", 1, "a")],
                [_hit("doc.pdf", 2, "b")],
                [_hit("doc.pdf", 3, "c")],
            ],
        ):
            results = search_multi_query(["q1", "q2", "q3"])
        keys = {(item["source"], item["chunk_index"]) for item in results}
        self.assertEqual(keys, {("doc.pdf", 1), ("doc.pdf", 2), ("doc.pdf", 3)})

    def test_duplicate_chunks_are_removed(self):
        with patch(
            "app.services.rag.multi_query_search.search_hybrid",
            side_effect=[
                [_hit("doc.pdf", 1, "same")],
                [_hit("doc.pdf", 1, "same")],
                [_hit("doc.pdf", 2, "other")],
            ],
        ):
            results = search_multi_query(["q1", "q2", "q3"])
        keys = [(item["source"], item["chunk_index"]) for item in results]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(results), 2)

    def test_rrf_ranks_chunks_in_multiple_lists_higher(self):
        fused = fuse_query_lists(
            [
                [_hit("doc.pdf", 1, "both"), _hit("doc.pdf", 2, "only-a")],
                [_hit("doc.pdf", 3, "only-b"), _hit("doc.pdf", 1, "both")],
                [],
            ],
            rrf_k=RRF_K,
            final_top_k=5,
        )
        self.assertEqual(fused[0]["chunk_index"], 1)
        self.assertAlmostEqual(fused[0]["rrf_score"], 1 / 61 + 1 / 62)

    def test_final_output_respects_top_k_five(self):
        lists = [[_hit("doc.pdf", index, f"c{index}")] for index in range(8)]
        fused = fuse_query_lists(lists, final_top_k=5)
        self.assertEqual(len(fused), 5)
        with patch(
            "app.services.rag.multi_query_search.search_hybrid",
            side_effect=[[_hit("doc.pdf", index)] for index in range(8)],
        ):
            results = search_multi_query([f"q{index}" for index in range(8)])
        self.assertEqual(len(results), 5)


class MultiQueryToolTests(unittest.TestCase):
    def test_tool_records_all_search_queries(self):
        with patch(
            "app.tools.rag_tools.rewrite_query",
            return_value="rewritten",
        ), patch(
            "app.tools.rag_tools.generate_alternative_queries",
            return_value=["alt-1", "rewritten", "alt-2"],
        ), patch(
            "app.tools.rag_tools.search_multi_query",
            return_value=[],
        ) as mock_search:
            payload = json.loads(
                search_knowledge_base.invoke({"query": "original question"})
            )
        mock_search.assert_called_once_with(
            ["rewritten", "alt-1", "alt-2"],
            rerank_query="original question",
        )
        self.assertEqual(payload["search_queries"], ["rewritten", "alt-1", "alt-2"])
        self.assertEqual(payload["query"], "original question")
        self.assertEqual(payload["rewritten_query"], "rewritten")


if __name__ == "__main__":
    unittest.main()
