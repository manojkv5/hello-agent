import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.rag.hybrid_search import search_hybrid
from app.services.rag.multi_query_search import search_multi_query
from app.services.rag.reranker import (
    get_cross_encoder,
    rerank_chunks,
    reset_cross_encoder,
)


def _hit(source, chunk_index, content="text", rrf_score=0.01):
    return {
        "source": source,
        "chunk_index": chunk_index,
        "content": content,
        "metadata": {},
        "rrf_score": rrf_score,
    }


class RerankChunksTests(unittest.TestCase):
    def setUp(self):
        reset_cross_encoder()

    def tearDown(self):
        reset_cross_encoder()

    def test_sorts_chunks_by_model_score_descending(self):
        model = MagicMock()
        model.predict.return_value = [0.10, 0.90, 0.40]
        chunks = [
            _hit("doc.pdf", 0, "low"),
            _hit("doc.pdf", 1, "high"),
            _hit("doc.pdf", 2, "mid"),
        ]
        with patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ):
            ranked = rerank_chunks("Safe Driver", chunks, top_k=5)
        self.assertEqual(
            [item["chunk_index"] for item in ranked],
            [1, 2, 0],
        )
        self.assertEqual(ranked[0]["reranker_score"], 0.90)
        self.assertEqual(ranked[1]["reranker_score"], 0.40)
        self.assertEqual(ranked[2]["reranker_score"], 0.10)
        pairs = model.predict.call_args.args[0]
        self.assertEqual(pairs[0], ("Safe Driver", "low"))
        self.assertEqual(ranked[0]["source"], "doc.pdf")
        self.assertEqual(ranked[0]["rrf_score"], 0.01)
        self.assertEqual(ranked[0]["metadata"], {})

    def test_top_k_truncation(self):
        model = MagicMock()
        model.predict.return_value = [0.1, 0.3, 0.2]
        chunks = [_hit("doc.pdf", index) for index in range(3)]
        with patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ):
            ranked = rerank_chunks("coverage", chunks, top_k=2)
        self.assertEqual(len(ranked), 2)
        self.assertEqual([item["chunk_index"] for item in ranked], [1, 2])

    def test_empty_candidate_list(self):
        with patch(
            "app.services.rag.reranker.get_cross_encoder",
        ) as mock_loader:
            ranked = rerank_chunks("coverage", [], top_k=5)
        self.assertEqual(ranked, [])
        mock_loader.assert_not_called()

    def test_model_is_loaded_once(self):
        fake_model = MagicMock()
        with patch(
            "sentence_transformers.CrossEncoder",
            return_value=fake_model,
        ) as ctor:
            first = get_cross_encoder()
            second = get_cross_encoder()
        self.assertIs(first, second)
        self.assertIs(first, fake_model)
        ctor.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def test_concurrent_initialization_loads_model_once(self):
        fake_model = MagicMock()
        started = threading.Event()
        release = threading.Event()

        def ctor(*args, **kwargs):
            started.set()
            release.wait(timeout=2)
            time.sleep(0.02)
            return fake_model

        with patch(
            "sentence_transformers.CrossEncoder",
            side_effect=ctor,
        ) as mock_ctor:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(get_cross_encoder) for _ in range(8)]
                self.assertTrue(started.wait(timeout=2))
                release.set()
                models = [future.result() for future in futures]
        self.assertTrue(all(item is fake_model for item in models))
        mock_ctor.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def test_empty_and_whitespace_content_is_filtered_before_predict(self):
        model = MagicMock()
        model.predict.return_value = [0.4, 0.9]
        chunks = [
            _hit("doc.pdf", 0, "   "),
            _hit("doc.pdf", 1, "keep-low"),
            {"source": "doc.pdf", "chunk_index": 2, "content": None, "rrf_score": 0.2},
            _hit("doc.pdf", 3, "keep-high"),
            _hit("doc.pdf", 4, ""),
        ]
        with patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ), self.assertLogs("app.services.rag.reranker", level="INFO") as logs:
            ranked = rerank_chunks("coverage", chunks, top_k=5)
        pairs = model.predict.call_args.args[0]
        self.assertEqual(
            pairs,
            [("coverage", "keep-low"), ("coverage", "keep-high")],
        )
        self.assertEqual([item["chunk_index"] for item in ranked], [3, 1])
        joined = "\n".join(logs.output)
        self.assertIn("5. CROSS-ENCODER RERANKING", joined)
        self.assertIn("candidates_in: 5", joined)
        self.assertIn("candidates_out: 2", joined)

    def test_all_empty_content_skips_model(self):
        with patch(
            "app.services.rag.reranker.get_cross_encoder",
        ) as mock_loader:
            ranked = rerank_chunks(
                "coverage",
                [_hit("doc.pdf", 0, " "), _hit("doc.pdf", 1, "")],
            )
        self.assertEqual(ranked, [])
        mock_loader.assert_not_called()

    def test_score_count_mismatch_raises(self):
        model = MagicMock()
        model.predict.return_value = [0.5]
        chunks = [_hit("doc.pdf", 0), _hit("doc.pdf", 1)]
        with patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ):
            with self.assertRaises(ValueError) as raised:
                rerank_chunks("coverage", chunks, top_k=5)
        self.assertIn("score count 1", str(raised.exception))
        self.assertIn("candidate count 2", str(raised.exception))

    def test_original_chunk_fields_are_preserved(self):
        model = MagicMock()
        model.predict.return_value = [0.7]
        chunk = {
            "source": "doc.pdf",
            "chunk_index": 4,
            "content": "collision coverage",
            "metadata": {"page": 2},
            "rrf_score": 0.03,
            "vector_rank": 1,
            "keyword_rank_position": 3,
            "similarity": 0.88,
        }
        with patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ):
            ranked = rerank_chunks("coverage", [chunk], top_k=1)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["metadata"], {"page": 2})
        self.assertEqual(ranked[0]["vector_rank"], 1)
        self.assertEqual(ranked[0]["keyword_rank_position"], 3)
        self.assertEqual(ranked[0]["similarity"], 0.88)
        self.assertEqual(ranked[0]["rrf_score"], 0.03)
        self.assertEqual(ranked[0]["reranker_score"], 0.7)


class RerankerIntegrationTests(unittest.TestCase):
    def setUp(self):
        reset_cross_encoder()

    def tearDown(self):
        reset_cross_encoder()

    def test_disabled_reranking_keeps_rrf_order(self):
        vector = [_hit("doc.pdf", 1, "first"), _hit("doc.pdf", 2, "second")]
        keyword = []
        with patch(
            "app.services.rag.hybrid_search.is_reranker_enabled",
            return_value=False,
        ), patch(
            "app.services.rag.hybrid_search.search_vector_chunks",
            return_value=vector,
        ), patch(
            "app.services.rag.hybrid_search.search_keyword_chunks",
            return_value=keyword,
        ), patch(
            "app.services.rag.hybrid_search.rerank_chunks",
        ) as mock_rerank:
            results = search_hybrid("Safe Driver")
        mock_rerank.assert_not_called()
        self.assertEqual([item["chunk_index"] for item in results], [1, 2])
        self.assertNotIn("reranker_score", results[0])

    def test_enabled_reranking_uses_model_order_and_top_k(self):
        vector = [_hit("doc.pdf", index) for index in range(3)]
        model = MagicMock()
        model.predict.return_value = [0.2, 0.9, 0.3]
        with patch(
            "app.services.rag.hybrid_search.is_reranker_enabled",
            return_value=True,
        ), patch(
            "app.services.rag.hybrid_search.search_vector_chunks",
            return_value=vector,
        ), patch(
            "app.services.rag.hybrid_search.search_keyword_chunks",
            return_value=[],
        ), patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ):
            results = search_hybrid("Safe Driver", final_top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual([item["chunk_index"] for item in results], [1, 2])
        self.assertEqual(results[0]["reranker_score"], 0.9)

    def test_model_init_failure_falls_back_to_rrf(self):
        vector = [_hit("doc.pdf", 4, "rrf-first"), _hit("doc.pdf", 5, "rrf-second")]
        with patch(
            "app.services.rag.hybrid_search.is_reranker_enabled",
            return_value=True,
        ), patch(
            "app.services.rag.hybrid_search.search_vector_chunks",
            return_value=vector,
        ), patch(
            "app.services.rag.hybrid_search.search_keyword_chunks",
            return_value=[],
        ), patch(
            "app.services.rag.hybrid_search.rerank_chunks",
            side_effect=RuntimeError("model download failed"),
        ):
            with self.assertLogs("app.services.rag.hybrid_search", level="ERROR"):
                results = search_hybrid("Safe Driver")
        self.assertEqual([item["chunk_index"] for item in results], [4, 5])
        self.assertNotIn("reranker_score", results[0])

    def test_inference_failure_falls_back_to_rrf(self):
        model = MagicMock()
        model.predict.side_effect = RuntimeError("cuda oom")
        vector = [_hit("doc.pdf", 8), _hit("doc.pdf", 9)]
        with patch(
            "app.services.rag.hybrid_search.is_reranker_enabled",
            return_value=True,
        ), patch(
            "app.services.rag.hybrid_search.search_vector_chunks",
            return_value=vector,
        ), patch(
            "app.services.rag.hybrid_search.search_keyword_chunks",
            return_value=[],
        ), patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ):
            with self.assertLogs("app.services.rag.hybrid_search", level="ERROR"):
                results = search_hybrid("Safe Driver")
        self.assertEqual([item["chunk_index"] for item in results], [8, 9])

    def test_multi_query_uses_original_query_when_enabled(self):
        model = MagicMock()
        model.predict.return_value = [0.1, 0.8]
        with patch(
            "app.services.rag.multi_query_search.is_reranker_enabled",
            return_value=True,
        ), patch(
            "app.services.rag.multi_query_search.search_hybrid",
            side_effect=[
                [_hit("doc.pdf", 1, "a")],
                [_hit("doc.pdf", 2, "b")],
            ],
        ), patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ):
            results = search_multi_query(
                ["rewritten", "alt"],
                rerank_query="original user question",
            )
        self.assertEqual(results[0]["chunk_index"], 2)
        pairs = model.predict.call_args.args[0]
        self.assertTrue(all(pair[0] == "original user question" for pair in pairs))

    def test_multi_query_skips_rerank_when_disabled(self):
        with patch(
            "app.services.rag.multi_query_search.is_reranker_enabled",
            return_value=False,
        ), patch(
            "app.services.rag.multi_query_search.search_hybrid",
            return_value=[_hit("doc.pdf", 1)],
        ), patch(
            "app.services.rag.multi_query_search.rerank_chunks",
        ) as mock_rerank:
            results = search_multi_query(["q1"])
        mock_rerank.assert_not_called()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_index"], 1)


if __name__ == "__main__":
    unittest.main()
