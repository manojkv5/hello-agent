import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.services.rag import document_ingestion, embedding_service, rag_repository
from app.services.rag.embedding_service import (
    EMBEDDING_DIMENSIONS,
    MAX_SEQUENCE_LENGTH,
    TARGET_CHUNK_TOKENS,
)
from app.services.rag.rag_repository import (
    DEFAULT_SIMILARITY_THRESHOLD,
    RagRepositoryError,
)
from app.tools.rag_tools import search_knowledge_base


def _db_configured() -> bool:
    return all(
        os.getenv(name, "").strip()
        for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    )


class EmbeddingServiceTests(unittest.TestCase):
    def test_embedding_has_384_dimensions(self):
        vector = embedding_service.embed_query("What is a New Jersey closing cost?")
        self.assertEqual(len(vector), EMBEDDING_DIMENSIONS)
        self.assertTrue(all(isinstance(value, float) for value in vector))

    def test_batch_embeddings_match_dimension(self):
        vectors = embedding_service.embed_texts(
            ["Earnest money is a deposit.", "Title insurance protects the lender."]
        )
        self.assertEqual(len(vectors), 2)
        self.assertTrue(all(len(vector) == EMBEDDING_DIMENSIONS for vector in vectors))

    def test_empty_query_is_rejected(self):
        with self.assertRaises(embedding_service.EmbeddingError):
            embedding_service.embed_query("   ")


class ChunkingTests(unittest.TestCase):
    def test_chunks_stay_within_minilm_token_limit(self):
        words = ["closing", "cost", "attorney", "title", "escrow"] * 80
        text = " ".join(words)
        chunks = document_ingestion.split_text_into_chunks(text)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            token_count = embedding_service.count_tokens(chunk)
            self.assertLessEqual(token_count, MAX_SEQUENCE_LENGTH - 2)
            self.assertLessEqual(token_count, TARGET_CHUNK_TOKENS)


class SimilarityThresholdTests(unittest.TestCase):
    def test_default_threshold_constant(self):
        self.assertEqual(DEFAULT_SIMILARITY_THRESHOLD, 0.45)

    def test_invalid_threshold_below_negative_one(self):
        with self.assertRaises(RagRepositoryError) as raised:
            rag_repository.search_similar_chunks(
                [0.0] * EMBEDDING_DIMENSIONS,
                similarity_threshold=-1.01,
            )
        self.assertIn("similarity_threshold", str(raised.exception))

    def test_invalid_threshold_above_one(self):
        with self.assertRaises(RagRepositoryError) as raised:
            rag_repository.search_similar_chunks(
                [0.0] * EMBEDDING_DIMENSIONS,
                similarity_threshold=1.01,
            )
        self.assertIn("similarity_threshold", str(raised.exception))

    def _capture_search(self, **kwargs):
        captured = {}

        class Cursor:
            def execute(self, sql, params=None):
                captured["sql"] = sql
                captured["params"] = params

            def fetchall(self):
                return []

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        class Connection:
            def cursor(self, row_factory=None):
                return Cursor()

        @contextmanager
        def fake_connection():
            yield Connection()

        embedding = [0.0] * EMBEDDING_DIMENSIONS
        with patch(
            "app.services.rag.rag_repository.get_connection",
            fake_connection,
        ):
            rag_repository.search_similar_chunks(embedding, **kwargs)
        return captured

    def test_default_threshold_is_passed_to_sql(self):
        captured = self._capture_search()
        self.assertIn(
            "1 - (embedding <=> %s::vector) >= %s",
            captured["sql"],
        )
        self.assertEqual(captured["params"][3], DEFAULT_SIMILARITY_THRESHOLD)
        self.assertEqual(captured["params"][3], 0.45)

    def test_custom_threshold_is_passed_to_sql(self):
        captured = self._capture_search(similarity_threshold=0.8)
        self.assertEqual(captured["params"][3], 0.8)


class SearchKnowledgeBaseToolTests(unittest.TestCase):
    def test_empty_knowledge_base_returns_clear_message(self):
        with patch("app.tools.rag_tools.rewrite_query", side_effect=lambda q: q), patch(
            "app.tools.rag_tools.generate_alternative_queries",
            return_value=[],
        ), patch("app.tools.rag_tools.search_multi_query", return_value=[]):
            payload = json.loads(search_knowledge_base.invoke({"query": "refund policy"}))
        self.assertTrue(payload["success"])
        self.assertEqual(payload["chunk_count"], 0)
        self.assertIn("empty", payload["message"].lower())

    def test_blank_query_returns_structured_error(self):
        payload = json.loads(search_knowledge_base.invoke({"query": "  "}))
        self.assertFalse(payload["success"])
        self.assertEqual(payload["error_code"], "INVALID_QUERY")

    def test_calls_multi_query_search_with_generated_queries(self):
        with patch(
            "app.tools.rag_tools.rewrite_query",
            return_value="safe driver discount included insurance quote",
        ), patch(
            "app.tools.rag_tools.generate_alternative_queries",
            return_value=["safe driver coverage", "safe driver included policy"],
        ), patch(
            "app.tools.rag_tools.search_multi_query",
            return_value=[],
        ) as mock_search:
            payload = json.loads(
                search_knowledge_base.invoke({"query": "Is Safe Driver included?"})
            )
        mock_search.assert_called_once_with(
            [
                "safe driver discount included insurance quote",
                "safe driver coverage",
                "safe driver included policy",
            ],
            rerank_query="Is Safe Driver included?",
        )
        self.assertEqual(payload["query"], "Is Safe Driver included?")
        self.assertEqual(
            payload["rewritten_query"],
            "safe driver discount included insurance quote",
        )
        self.assertEqual(len(payload["search_queries"]), 3)

    def test_structured_results_match_previous_chunk_format(self):
        with patch("app.tools.rag_tools.rewrite_query", side_effect=lambda q: q), patch(
            "app.tools.rag_tools.generate_alternative_queries",
            return_value=[],
        ), patch(
            "app.tools.rag_tools.search_multi_query",
            return_value=[
                {
                    "source": "closing.txt",
                    "chunk_index": 0,
                    "content": "Attorney review is typically three days.",
                    "metadata": {"filename": "closing.txt"},
                    "vector_rank": 1,
                    "keyword_rank_position": 2,
                    "rrf_score": 0.032,
                    "similarity": 0.91,
                    "distance": 0.09,
                }
            ],
        ):
            payload = json.loads(
                search_knowledge_base.invoke({"query": "How long is attorney review?"})
            )
        chunk = payload["chunks"][0]
        self.assertEqual(
            set(chunk),
            {"source", "chunk_index", "content", "metadata", "similarity", "distance"},
        )
        self.assertEqual(chunk["source"], "closing.txt")
        self.assertEqual(chunk["chunk_index"], 0)
        self.assertIn("Attorney review", chunk["content"])
        self.assertEqual(chunk["metadata"], {"filename": "closing.txt"})
        self.assertEqual(chunk["similarity"], 0.91)
        self.assertEqual(chunk["distance"], 0.09)
        self.assertNotIn("rrf_score", chunk)
        self.assertNotIn("vector_rank", chunk)

    def test_retrieval_error_is_search_error(self):
        with patch("app.tools.rag_tools.rewrite_query", side_effect=lambda q: q), patch(
            "app.tools.rag_tools.generate_alternative_queries",
            return_value=[],
        ), patch(
            "app.tools.rag_tools.search_multi_query",
            side_effect=RagRepositoryError("hybrid failed"),
        ):
            payload = json.loads(search_knowledge_base.invoke({"query": "Safe Driver"}))
        self.assertFalse(payload["success"])
        self.assertEqual(payload["error_code"], "SEARCH_ERROR")
        self.assertEqual(payload["message"], "hybrid failed")
        self.assertEqual(payload["chunks"], [])


@unittest.skipUnless(_db_configured(), "PostgreSQL environment is not configured")
class LiveRagTests(unittest.TestCase):
    def setUp(self):
        from app.services.rag import rag_repository

        rag_repository.ensure_schema()
        self.repository = rag_repository
        self.sources = []

    def tearDown(self):
        for source in self.sources:
            self.repository.delete_source(source)

    def _write_and_ingest(self, name: str, text: str) -> dict:
        folder = Path(tempfile.mkdtemp(prefix="hello-agent-rag-"))
        path = folder / name
        path.write_text(text, encoding="utf-8")
        self.sources.append(name)
        return document_ingestion.ingest_document(path)

    def test_ingestion_stores_chunks(self):
        result = self._write_and_ingest(
            "unittest-rag-closing.txt",
            "New Jersey home buyers typically complete an attorney review period. "
            "Earnest money is held in escrow until closing.",
        )
        self.assertEqual(result["embedding_dimensions"], EMBEDDING_DIMENSIONS)
        self.assertGreaterEqual(result["chunk_count"], 1)
        self.assertEqual(
            self.repository.count_chunks("unittest-rag-closing.txt"),
            result["chunk_count"],
        )

    def test_reingest_does_not_duplicate_chunks(self):
        first = self._write_and_ingest(
            "unittest-rag-duplicate.txt",
            "Title insurance protects against defects in the chain of title.",
        )
        second = self._write_and_ingest(
            "unittest-rag-duplicate.txt",
            "Title insurance protects against defects in the chain of title. "
            "The buyer may purchase an owner's policy.",
        )
        self.assertEqual(
            self.repository.count_chunks("unittest-rag-duplicate.txt"),
            second["chunk_count"],
        )
        self.assertGreaterEqual(second["chunk_count"], first["chunk_count"])

    def test_similarity_search_returns_most_relevant_chunk(self):
        self._write_and_ingest(
            "unittest-rag-title.txt",
            "Title insurance protects a buyer if someone else claims ownership "
            "of the property after closing.",
        )
        self._write_and_ingest(
            "unittest-rag-math.txt",
            "Multiplication is repeated addition and is unrelated to real estate closing.",
        )
        embedding = embedding_service.embed_query(
            "What does title insurance protect against?"
        )
        results = self.repository.search_similar_chunks(embedding, top_k=2)
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "unittest-rag-title.txt")
        self.assertIn("title insurance", results[0]["content"].lower())
        self.assertTrue(
            all(
                item["similarity"] >= DEFAULT_SIMILARITY_THRESHOLD
                for item in results
            )
        )

    def test_custom_threshold_filters_weaker_matches(self):
        self._write_and_ingest(
            "unittest-rag-threshold-title.txt",
            "Title insurance protects a buyer if someone else claims ownership "
            "of the property after closing.",
        )
        embedding = embedding_service.embed_query(
            "What does title insurance protect against?"
        )
        default_hits = self.repository.search_similar_chunks(embedding, top_k=5)
        strict_hits = self.repository.search_similar_chunks(
            embedding,
            top_k=5,
            similarity_threshold=0.8,
        )
        self.assertGreaterEqual(len(default_hits), 1)
        self.assertTrue(
            all(item["similarity"] >= 0.8 for item in strict_hits)
        )
        self.assertLessEqual(len(strict_hits), len(default_hits))

    def test_no_chunks_when_all_results_are_below_threshold(self):
        self._write_and_ingest(
            "unittest-rag-threshold-empty.txt",
            "Title insurance protects a buyer if someone else claims ownership "
            "of the property after closing.",
        )
        embedding = embedding_service.embed_query(
            "How do I bake a chocolate cake with strawberries?"
        )
        results = self.repository.search_similar_chunks(
            embedding,
            top_k=5,
            similarity_threshold=0.99,
        )
        self.assertEqual(results, [])
        self.assertTrue(
            all(item["similarity"] >= 0.99 for item in results)
        )

    def test_search_knowledge_base_returns_structured_live_results(self):
        self._write_and_ingest(
            "unittest-rag-escrow.txt",
            "Earnest money is deposited into an escrow account and credited at closing.",
        )
        payload = json.loads(
            search_knowledge_base.invoke(
                {"query": "Where is earnest money held before closing?"}
            )
        )
        self.assertTrue(payload["success"])
        self.assertGreaterEqual(payload["chunk_count"], 1)
        self.assertIn("source", payload["chunks"][0])
        self.assertIn("content", payload["chunks"][0])
        self.assertTrue(
            any("escrow" in chunk["content"].lower() for chunk in payload["chunks"])
        )


if __name__ == "__main__":
    unittest.main()
