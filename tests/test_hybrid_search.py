import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.rag.hybrid_search import combine_rrf, search_hybrid
from app.services.rag.keyword_search import search_keyword_chunks
from app.services.rag.rag_repository import RagRepositoryError


def _hit(source, chunk_index, content="text"):
    return {
        "source": source,
        "chunk_index": chunk_index,
        "content": content,
        "metadata": {},
    }


class ReciprocalRankFusionTests(unittest.TestCase):
    def setUp(self):
        self._rerank_patch = patch(
            "app.services.rag.hybrid_search.is_reranker_enabled",
            return_value=False,
        )
        self._rerank_patch.start()

    def tearDown(self):
        self._rerank_patch.stop()

    def test_chunk_in_both_lists_gets_both_rank_contributions(self):
        vector = [_hit("doc.pdf", 1, "both"), _hit("doc.pdf", 2, "vector-only")]
        keyword = [_hit("doc.pdf", 3, "keyword-only"), _hit("doc.pdf", 1, "both")]
        fused = combine_rrf(vector, keyword, rrf_k=60)
        keys = [(item["source"], item["chunk_index"]) for item in fused]
        self.assertEqual(len(keys), len(set(keys)))
        both = next(item for item in fused if item["chunk_index"] == 1)
        self.assertEqual(both["vector_rank"], 1)
        self.assertEqual(both["keyword_rank_position"], 2)
        self.assertAlmostEqual(both["rrf_score"], 1 / 61 + 1 / 62)
        vector_only = next(item for item in fused if item["chunk_index"] == 2)
        keyword_only = next(item for item in fused if item["chunk_index"] == 3)
        self.assertIsNone(vector_only["keyword_rank_position"])
        self.assertIsNone(keyword_only["vector_rank"])
        self.assertEqual(fused[0]["chunk_index"], 1)

    def test_empty_keyword_results_keep_vector_hits(self):
        fused = combine_rrf([_hit("doc.pdf", 4, "vector")], [], rrf_k=60)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["vector_rank"], 1)
        self.assertIsNone(fused[0]["keyword_rank_position"])

    def test_empty_vector_results_keep_keyword_hits(self):
        fused = combine_rrf([], [_hit("doc.pdf", 5, "keyword")], rrf_k=60)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["keyword_rank_position"], 1)
        self.assertIsNone(fused[0]["vector_rank"])

    def test_both_empty_returns_empty_list(self):
        self.assertEqual(combine_rrf([], []), [])

    def test_search_hybrid_survives_empty_retrieval(self):
        with patch(
            "app.services.rag.hybrid_search.search_vector_chunks",
            return_value=[],
        ), patch(
            "app.services.rag.hybrid_search.search_keyword_chunks",
            return_value=[],
        ):
            self.assertEqual(search_hybrid("Safe Driver"), [])

    def test_search_hybrid_survives_retrieval_exceptions(self):
        with patch(
            "app.services.rag.hybrid_search.search_vector_chunks",
            side_effect=RuntimeError("vector down"),
        ), patch(
            "app.services.rag.hybrid_search.search_keyword_chunks",
            return_value=[_hit("doc.pdf", 7, "keyword")],
        ):
            results = search_hybrid("Safe Driver")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["keyword_rank_position"], 1)
        self.assertIsNone(results[0]["vector_rank"])


class KeywordSearchValidationTests(unittest.TestCase):
    def test_blank_query_is_rejected(self):
        with self.assertRaises(RagRepositoryError):
            search_keyword_chunks("   ")

    def test_invalid_top_k_is_rejected(self):
        with self.assertRaises(RagRepositoryError):
            search_keyword_chunks("Safe Driver", top_k=0)


if __name__ == "__main__":
    unittest.main()
