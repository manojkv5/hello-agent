import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.rag.hybrid_search import search_hybrid
from app.services.rag.multi_query_search import search_multi_query
from app.services.rag.reranker import rerank_chunks
from app.services.rag.retrieval_diagnostics import (
    WATCH_CHUNK_INDEX,
    log_rrf_candidates,
    log_watch_chunk_outcome,
)


def _hit(source, chunk_index, content="text", rrf_score=0.01, **extra):
    item = {
        "source": source,
        "chunk_index": chunk_index,
        "content": content,
        "metadata": {},
        "rrf_score": rrf_score,
    }
    item.update(extra)
    return item


class RetrievalDiagnosticsTests(unittest.TestCase):
    def test_rrf_log_marks_watch_chunk_absent(self):
        candidates = [_hit("quote.pdf", index, rrf_score=0.02 - index * 0.001) for index in range(5)]
        with self.assertLogs("app.services.rag.retrieval_diagnostics", level="INFO") as logs:
            log_rrf_candidates(candidates)
        joined = "\n".join(logs.output)
        self.assertIn("RRF CANDIDATES (pre-rerank)", joined)
        self.assertIn("chunk_index=0", joined)
        self.assertIn(
            f"watch chunk_index={WATCH_CHUNK_INDEX}: absent "
            "(excluded during RRF candidate selection)",
            joined,
        )

    def test_rrf_log_marks_watch_chunk_present(self):
        candidates = [
            _hit("quote.pdf", 3, rrf_score=0.03),
            _hit("quote.pdf", 7, rrf_score=0.02),
        ]
        with self.assertLogs("app.services.rag.retrieval_diagnostics", level="INFO") as logs:
            log_rrf_candidates(candidates)
        joined = "\n".join(logs.output)
        self.assertIn("watch chunk_index=7: present rrf_rank=2 rrf_score=0.020000", joined)

    def test_verdict_excluded_during_rrf(self):
        with self.assertLogs("app.services.rag.retrieval_diagnostics", level="INFO") as logs:
            log_watch_chunk_outcome(
                rrf_candidates=[_hit("quote.pdf", 1)],
                ce_scored=[],
                final_chunks=[_hit("quote.pdf", 1)],
                reranked=True,
            )
        self.assertIn(
            "EXCLUDED during RRF candidate selection",
            "\n".join(logs.output),
        )

    def test_verdict_dropped_by_cross_encoder(self):
        rrf = [_hit("quote.pdf", index) for index in (1, 2, 3, 4, 5, 7)]
        scored = [
            {**_hit("quote.pdf", 1), "reranker_score": 0.9},
            {**_hit("quote.pdf", 2), "reranker_score": 0.8},
            {**_hit("quote.pdf", 3), "reranker_score": 0.7},
            {**_hit("quote.pdf", 4), "reranker_score": 0.6},
            {**_hit("quote.pdf", 5), "reranker_score": 0.5},
            {**_hit("quote.pdf", 7), "reranker_score": 0.1},
        ]
        final = scored[:5]
        with self.assertLogs("app.services.rag.retrieval_diagnostics", level="INFO") as logs:
            log_watch_chunk_outcome(
                rrf_candidates=rrf,
                ce_scored=scored,
                final_chunks=final,
                reranked=True,
            )
        joined = "\n".join(logs.output)
        self.assertIn("DROPPED by Cross-Encoder", joined)
        self.assertIn("rrf_rank=6", joined)
        self.assertIn("ce_rank=6", joined)

    def test_rerank_logs_all_scores_and_final_five(self):
        model = MagicMock()
        scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.05]
        chunks = [_hit("quote.pdf", index, content=f"c{index}") for index in (1, 2, 3, 4, 5, 7)]
        model.predict.return_value = scores
        with patch(
            "app.services.rag.reranker.get_cross_encoder",
            return_value=model,
        ), self.assertLogs("app.services.rag.retrieval_diagnostics", level="INFO") as logs:
            ranked = rerank_chunks("coverage", chunks, top_k=5)
        self.assertEqual([item["chunk_index"] for item in ranked], [5, 4, 3, 2, 1])
        joined = "\n".join(logs.output)
        self.assertIn("CROSS-ENCODER SCORES (all scored candidates)", joined)
        self.assertIn("count: 6", joined)
        self.assertIn("FINAL CHUNKS", joined)
        self.assertIn("count: 5", joined)
        self.assertIn("DROPPED by Cross-Encoder", joined)
        self.assertNotIn("chunk_index=7", " ".join(str(item.get("chunk_index")) for item in ranked))

    def test_hybrid_logs_rrf_candidates_when_not_multi_query_inner_call(self):
        vector = [_hit("quote.pdf", 7, "liability 500000"), _hit("quote.pdf", 1, "other")]
        with patch(
            "app.services.rag.hybrid_search.is_reranker_enabled",
            return_value=False,
        ), patch(
            "app.services.rag.hybrid_search.search_vector_chunks",
            return_value=vector,
        ), patch(
            "app.services.rag.hybrid_search.search_keyword_chunks",
            return_value=[],
        ), self.assertLogs("app.services.rag.retrieval_diagnostics", level="INFO") as logs:
            results = search_hybrid("coverage")
        self.assertEqual(results[0]["chunk_index"], 7)
        joined = "\n".join(logs.output)
        self.assertIn("RRF CANDIDATES (pre-rerank)", joined)
        self.assertIn("SELECTED final_rank=1", joined)

    def test_multi_query_inner_hybrid_does_not_log_rrf(self):
        with patch(
            "app.services.rag.hybrid_search.is_reranker_enabled",
            return_value=False,
        ), patch(
            "app.services.rag.hybrid_search.search_vector_chunks",
            return_value=[_hit("quote.pdf", 1)],
        ), patch(
            "app.services.rag.hybrid_search.search_keyword_chunks",
            return_value=[],
        ), patch(
            "app.services.rag.hybrid_search.log_rrf_candidates",
        ) as mock_rrf:
            results = search_hybrid("coverage", apply_rerank=False)
        self.assertEqual(len(results), 1)
        mock_rrf.assert_not_called()

    def test_multi_query_logs_fused_rrf_once(self):
        with patch(
            "app.services.rag.multi_query_search.is_reranker_enabled",
            return_value=False,
        ), patch(
            "app.services.rag.multi_query_search.search_hybrid",
            return_value=[_hit("quote.pdf", 7, rrf_score=0.04)],
        ), self.assertLogs("app.services.rag.retrieval_diagnostics", level="INFO") as logs:
            search_multi_query(["q1", "q2"])
        joined = "\n".join(logs.output)
        self.assertEqual(joined.count("RRF CANDIDATES (pre-rerank)"), 1)
        self.assertIn("watch chunk_index=7: present", joined)
        self.assertIn("SELECTED final_rank=1", joined)


if __name__ == "__main__":
    unittest.main()
