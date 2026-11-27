import fnmatch
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cache.metrics import read_metrics
from app.cache.semantic_cache import (
    HITS_SUFFIX,
    _hits_key,
    cosine_similarity,
    get_cached_response,
    store_cached_response,
)
from app.services.rag.embedding_service import EMBEDDING_DIMENSIONS, MODEL_NAME


class FakeValkey:
    """Minimal redis-py stand-in that uses SCAN-style iteration, not KEYS."""

    def __init__(self):
        self._data: dict[str, str] = {}
        self._expires: dict[str, float] = {}
        self._lock = threading.Lock()
        self.fail = False
        self.fail_incr = False
        self.scan_calls = 0

    def _raise_if_down(self):
        if self.fail:
            raise ConnectionError("Valkey is down")

    def _purge_expired(self, key: str) -> None:
        expires_at = self._expires.get(key)
        if expires_at is not None and expires_at <= time.time():
            self._data.pop(key, None)
            self._expires.pop(key, None)

    def ping(self):
        self._raise_if_down()
        return True

    def set(self, key, value, ex=None):
        self._raise_if_down()
        self._data[key] = str(value) if not isinstance(value, str) else value
        if ex is None:
            self._expires.pop(key, None)
        else:
            self._expires[key] = time.time() + float(ex)
        return True

    def get(self, key):
        self._raise_if_down()
        self._purge_expired(key)
        return self._data.get(key)

    def incr(self, key, amount=1):
        if self.fail_incr:
            raise ConnectionError("hit counter unavailable")
        self._raise_if_down()
        with self._lock:
            self._purge_expired(key)
            current = int(self._data.get(key) or 0)
            current += int(amount)
            self._data[key] = str(current)
            return current

    def incrby(self, key, amount):
        return self.incr(key, amount)

    def scan_iter(self, match=None, count=100):
        self._raise_if_down()
        self.scan_calls += 1
        for key in list(self._data):
            self._purge_expired(key)
            if key not in self._data:
                continue
            if match and not fnmatch.fnmatch(key, match):
                continue
            yield key


def _payload_keys(client) -> list[str]:
    return [
        key
        for key in client._data
        if not str(key).endswith(HITS_SUFFIX)
        and ":metrics:" not in str(key)
    ]


def _payload_key(client) -> str:
    keys = _payload_keys(client)
    if not keys:
        raise AssertionError("no semantic cache payload keys")
    return keys[0]


def _hit_count(client, key: str | None = None) -> int:
    entry_key = key or _payload_key(client)
    return int(client.get(_hits_key(entry_key)) or 0)


def _vec(*ones_at: int, size: int = EMBEDDING_DIMENSIONS) -> list[float]:
    vector = [0.0] * size
    for index in ones_at:
        vector[index] = 1.0
    return vector


def _rag_response(**overrides) -> dict:
    payload = {
        "success": True,
        "query": "What is my insurance premium?",
        "rewritten_query": "insurance premium quote",
        "search_queries": ["insurance premium quote", "policy premium amount"],
        "chunk_count": 1,
        "chunks": [
            {
                "source": "All State car Insurance Quote.pdf",
                "chunk_index": 3,
                "content": "Six-month premium is $1,204.00.",
                "metadata": {"page": 2, "section": "Premium"},
                "similarity": 0.81,
                "distance": 0.19,
            }
        ],
        "answer": "Your six-month premium is $1,204.00.",
        "metadata": {"tool": "search_knowledge_base"},
    }
    payload.update(overrides)
    return payload


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_vectors_are_one(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_orthogonal_vectors_are_zero(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)


class SemanticCacheTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeValkey()
        self.embed_map = {
            "what is my insurance premium?": _vec(0),
            "how much is my insurance premium?": _vec(0),
            "is safe driver included?": _vec(1),
        }
        self.patches = [
            patch("app.cache.semantic_cache.get_client", side_effect=self._get_client),
            patch("app.cache.semantic_cache.reset_client"),
            patch("app.cache.semantic_cache.embed_query", side_effect=self._embed),
            patch("app.cache.semantic_cache.is_enabled", return_value=True),
            patch("app.cache.semantic_cache.similarity_threshold", return_value=0.88),
            patch("app.cache.semantic_cache.ttl_seconds", return_value=60),
            patch(
                "app.cache.semantic_cache.knowledge_base_id",
                return_value="local-pgvector",
            ),
            patch(
                "app.cache.semantic_cache.embedding_model_name",
                return_value=MODEL_NAME,
            ),
            patch(
                "app.cache.semantic_cache.embedding_dimensions",
                return_value=EMBEDDING_DIMENSIONS,
            ),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def _get_client(self):
        return None if self.client is None else self.client

    def _embed(self, text: str) -> list[float]:
        key = text.strip().lower()
        if key not in self.embed_map:
            raise AssertionError(f"unexpected embed_query input: {text!r}")
        return list(self.embed_map[key])

    def test_similar_questions_return_cached_rag_response(self):
        stored = store_cached_response(
            "What is my insurance premium?",
            _rag_response(),
        )
        self.assertTrue(stored)
        result = get_cached_response("How much is my insurance premium?")
        self.assertIsNotNone(result)
        self.assertTrue(result["success"])
        self.assertEqual(result["answer"], "Your six-month premium is $1,204.00.")
        self.assertEqual(result["chunk_count"], 1)
        self.assertEqual(
            result["chunks"][0]["source"],
            "All State car Insurance Quote.pdf",
        )

    def test_opposite_questions_do_not_return_cached_response(self):
        store_cached_response(
            "What is my insurance premium?",
            _rag_response(),
        )
        result = get_cached_response("Is Safe Driver included?")
        self.assertIsNone(result)

    def test_citations_and_sources_are_preserved(self):
        original = _rag_response(
            chunks=[
                {
                    "source": "All State car Insurance Quote.pdf",
                    "chunk_index": 3,
                    "content": "Six-month premium is $1,204.00.",
                    "metadata": {"page": 2},
                    "similarity": 0.81,
                    "distance": 0.19,
                },
                {
                    "source": "NJ closing costs.txt",
                    "chunk_index": 0,
                    "content": "Title insurance is a closing cost.",
                    "metadata": {"page": 1},
                    "similarity": 0.55,
                    "distance": 0.45,
                },
            ]
        )
        store_cached_response("What is my insurance premium?", original)
        result = get_cached_response("What is my insurance premium?")
        self.assertEqual(result["chunk_count"], 2)
        self.assertEqual(
            [chunk["source"] for chunk in result["chunks"]],
            [
                "All State car Insurance Quote.pdf",
                "NJ closing costs.txt",
            ],
        )
        self.assertEqual(result["chunks"][0]["chunk_index"], 3)
        self.assertEqual(result["chunks"][0]["metadata"]["page"], 2)
        self.assertEqual(result["chunks"][0]["similarity"], 0.81)
        self.assertEqual(
            result["rewritten_query"],
            "insurance premium quote",
        )
        self.assertEqual(
            result["search_queries"],
            ["insurance premium quote", "policy premium amount"],
        )
        self.assertEqual(result["metadata"]["tool"], "search_knowledge_base")

    def test_different_users_reuse_the_same_cache_entry(self):
        store_cached_response(
            "What is my insurance premium?",
            _rag_response(),
        )
        john = get_cached_response("How much is my insurance premium?")
        mary = get_cached_response("What is my insurance premium?")
        self.assertEqual(john["answer"], mary["answer"])
        self.assertEqual(
            john["chunks"][0]["source"],
            "All State car Insurance Quote.pdf",
        )

    def test_different_knowledge_bases_do_not_share_entries(self):
        store_cached_response(
            "What is my insurance premium?",
            _rag_response(answer="KB A premium."),
            knowledge_base="kb-a",
        )
        key = _payload_key(self.client)
        self.assertTrue(key.startswith("hello-agent:semantic-cache:kb-a:"))
        self.assertNotIn("john", key)
        self.assertIsNone(
            get_cached_response(
                "What is my insurance premium?",
                knowledge_base="kb-b",
            )
        )
        hit = get_cached_response(
            "What is my insurance premium?",
            knowledge_base="kb-a",
        )
        self.assertEqual(hit["answer"], "KB A premium.")

    def test_incompatible_embedding_model_is_ignored(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        raw_key = _payload_key(self.client)
        payload = json.loads(self.client._data[raw_key])
        payload["embedding_model"] = "other-model/not-minilm"
        self.client._data[raw_key] = json.dumps(payload)
        result = get_cached_response("What is my insurance premium?")
        self.assertIsNone(result)

    def test_incompatible_embedding_dimensions_are_ignored(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        raw_key = _payload_key(self.client)
        payload = json.loads(self.client._data[raw_key])
        payload["embedding_dimensions"] = 8
        payload["embedding"] = [1.0, 0.0]
        self.client._data[raw_key] = json.dumps(payload)
        result = get_cached_response("What is my insurance premium?")
        self.assertIsNone(result)

    def test_ttl_expires_entry(self):
        with patch("app.cache.semantic_cache.ttl_seconds", return_value=1):
            store_cached_response(
                "What is my insurance premium?",
                _rag_response(),
            )
        key = _payload_key(self.client)
        self.client._expires[key] = time.time() - 1
        result = get_cached_response("What is my insurance premium?")
        self.assertIsNone(result)

    def test_does_not_cache_failed_empty_or_incomplete_responses(self):
        self.assertFalse(
            store_cached_response(
                "What is my insurance premium?",
                {
                    "success": False,
                    "error_code": "SEARCH_ERROR",
                    "chunks": [],
                    "chunk_count": 0,
                },
            )
        )
        self.assertFalse(
            store_cached_response(
                "What is my insurance premium?",
                _rag_response(chunks=[]),
            )
        )
        self.assertFalse(
            store_cached_response(
                "What is my insurance premium?",
                _rag_response(
                    chunks=[{"source": "doc.pdf", "content": "", "chunk_index": 0}]
                ),
            )
        )
        self.assertFalse(
            store_cached_response(
                "What is my insurance premium?",
                _rag_response(answer="   "),
            )
        )
        self.assertIsNone(get_cached_response("What is my insurance premium?"))

    def test_stored_entry_includes_embedding_model(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        payload = json.loads(self.client._data[_payload_key(self.client)])
        self.assertEqual(payload["embedding_model"], MODEL_NAME)
        self.assertEqual(payload["embedding_dimensions"], EMBEDDING_DIMENSIONS)
        self.assertEqual(len(payload["embedding"]), EMBEDDING_DIMENSIONS)
        self.assertEqual(
            payload["response"]["chunks"][0]["source"],
            "All State car Insurance Quote.pdf",
        )

    def test_first_question_creates_a_cache_entry(self):
        with self.assertLogs("app.cache.semantic_cache", level="INFO") as logs:
            created = store_cached_response(
                "What is my insurance premium?",
                _rag_response(answer="Original premium."),
            )
        self.assertTrue(created)
        self.assertEqual(len(_payload_keys(self.client)), 1)
        self.assertIn("semantic cache store created", "\n".join(logs.output))

    def test_storing_the_same_question_twice_does_not_create_another_entry(self):
        store_cached_response(
            "What is my insurance premium?",
            _rag_response(answer="Original premium."),
        )
        original_key = _payload_key(self.client)
        original = json.loads(self.client._data[original_key])
        first_keys = set(_payload_keys(self.client))
        reused = store_cached_response(
            "What is my insurance premium?",
            _rag_response(answer="Updated premium."),
        )
        self.assertTrue(reused)
        self.assertEqual(len(_payload_keys(self.client)), 1)
        self.assertEqual(set(_payload_keys(self.client)), first_keys)
        cached = json.loads(self.client._data[original_key])
        self.assertEqual(cached["question"], original["question"])
        self.assertEqual(cached["response"]["answer"], "Original premium.")

    def test_similar_question_does_not_overwrite_original_entry(self):
        store_cached_response(
            "What is my insurance premium?",
            _rag_response(answer="Original premium."),
        )
        original_key = _payload_key(self.client)
        original = json.loads(self.client._data[original_key])
        with self.assertLogs("app.cache.semantic_cache", level="INFO") as logs:
            store_cached_response(
                "How much is my insurance premium?",
                _rag_response(
                    query="How much is my insurance premium?",
                    answer="Paraphrase premium.",
                ),
            )
        self.assertEqual(len(_payload_keys(self.client)), 1)
        self.assertEqual(_payload_key(self.client), original_key)
        self.assertIn("semantic cache store reused", "\n".join(logs.output))
        cached = json.loads(self.client._data[original_key])
        self.assertEqual(cached["question"], original["question"])
        self.assertEqual(cached["response"]["answer"], "Original premium.")
        hit = get_cached_response("How much is my insurance premium?")
        self.assertEqual(hit["answer"], "Original premium.")

    def test_storing_an_unrelated_question_creates_a_new_key(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        with self.assertLogs("app.cache.semantic_cache", level="INFO") as logs:
            store_cached_response(
                "Is Safe Driver included?",
                _rag_response(
                    query="Is Safe Driver included?",
                    answer="Yes, Safe Driver is included.",
                    chunks=[
                        {
                            "source": "All State car Insurance Quote.pdf",
                            "chunk_index": 5,
                            "content": "Safe Driver discount is included.",
                            "metadata": {},
                        }
                    ],
                ),
            )
        self.assertEqual(len(_payload_keys(self.client)), 2)
        self.assertIn("semantic cache store created", "\n".join(logs.output))

    def test_similar_question_does_not_refresh_ttl(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        key = _payload_key(self.client)
        original_expiry = time.time() + 5
        self.client._expires[key] = original_expiry
        with patch("app.cache.semantic_cache.ttl_seconds", return_value=60):
            store_cached_response(
                "How much is my insurance premium?",
                _rag_response(query="How much is my insurance premium?"),
            )
        self.assertEqual(len(_payload_keys(self.client)), 1)
        self.assertEqual(self.client._expires[key], original_expiry)

    def test_store_does_not_reuse_incompatible_embedding_model_keys(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        raw_key = _payload_key(self.client)
        payload = json.loads(self.client._data[raw_key])
        payload["embedding_model"] = "other-model/not-minilm"
        self.client._data[raw_key] = json.dumps(payload)
        store_cached_response("What is my insurance premium?", _rag_response())
        self.assertEqual(len(_payload_keys(self.client)), 2)

    def test_failed_store_does_not_create_a_key(self):
        self.assertFalse(
            store_cached_response(
                "What is my insurance premium?",
                {"success": False, "error_code": "SEARCH_ERROR", "chunks": []},
            )
        )
        self.assertEqual(len(self.client._data), 0)

    def test_valkey_connection_failure_is_a_miss(self):
        self.client.fail = True
        self.assertFalse(
            store_cached_response(
                "What is my insurance premium?",
                _rag_response(),
            )
        )
        self.assertIsNone(get_cached_response("What is my insurance premium?"))

    def test_lookup_logs_hit_and_similarity(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        with self.assertLogs("app.cache.semantic_cache", level="INFO") as logs:
            get_cached_response("How much is my insurance premium?")
        joined = "\n".join(logs.output)
        self.assertIn("1. SEMANTIC CACHE", joined)
        self.assertIn("status: HIT", joined)
        self.assertIn("similarity:", joined)
        self.assertIn("lookup_ms:", joined)
        self.assertIn("connection_ms:", joined)
        self.assertIn("embedding_ms:", joined)
        self.assertIn("scan_ms:", joined)
        self.assertIn("similarity_ms:", joined)
        self.assertIn("result_ms:", joined)
        self.assertIn("entries_scanned:", joined)
        self.assertIn("skipped_retrieval: true", joined)
        self.assertIn("skipped_llm_generation: true", joined)
        self.assertIn("hit_count: 1", joined)
        self.assertNotIn("semantic cache lookup started", joined)
        self.assertNotIn("semantic cache candidate similarity=", joined)

    def test_hit_count_get_failure_logs_unknown_and_still_returns(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        original_get = self.client.get

        def flaky_get(key):
            if str(key).endswith(":hits"):
                raise ConnectionError("get failed")
            return original_get(key)

        self.client.get = flaky_get
        with self.assertLogs("app.cache.semantic_cache", level="INFO") as logs:
            result = get_cached_response("What is my insurance premium?")
        self.assertEqual(result["answer"], "Your six-month premium is $1,204.00.")
        self.assertIn("hit_count: unknown", "\n".join(logs.output))

    def test_new_entry_starts_with_hit_count_zero(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        self.assertEqual(_hit_count(self.client), 0)
        payload = json.loads(self.client._data[_payload_key(self.client)])
        self.assertNotIn("hit_count", payload)

    def test_lookups_record_hit_and_miss_metrics(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        get_cached_response("What is my insurance premium?")
        get_cached_response("Is Safe Driver included?")
        stats = read_metrics(self.client)
        self.assertEqual(stats["lookups"], 2)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)

    def test_first_cache_hit_increments_to_one(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        result = get_cached_response("What is my insurance premium?")
        self.assertEqual(result["answer"], "Your six-month premium is $1,204.00.")
        self.assertEqual(_hit_count(self.client), 1)

    def test_subsequent_hits_increment_correctly(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        get_cached_response("What is my insurance premium?")
        get_cached_response("How much is my insurance premium?")
        get_cached_response("What is my insurance premium?")
        self.assertEqual(_hit_count(self.client), 3)

    def test_concurrent_increments_do_not_lose_counts(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        errors = []

        def lookup():
            try:
                get_cached_response("What is my insurance premium?")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=lookup) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(_hit_count(self.client), 20)

    def test_counter_failure_still_returns_cached_response(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        self.client.fail_incr = True
        with self.assertLogs("app.cache.semantic_cache", level="WARNING") as logs:
            result = get_cached_response("What is my insurance premium?")
        self.assertEqual(result["answer"], "Your six-month premium is $1,204.00.")
        self.assertIn("hit_count increment failed", "\n".join(logs.output))
        self.assertEqual(_hit_count(self.client), 0)

    def test_hit_count_increment_does_not_refresh_entry_ttl(self):
        store_cached_response("What is my insurance premium?", _rag_response())
        key = _payload_key(self.client)
        original_expiry = time.time() + 30
        self.client._expires[key] = original_expiry
        get_cached_response("What is my insurance premium?")
        self.assertEqual(self.client._expires[key], original_expiry)
        self.assertEqual(_hit_count(self.client), 1)
        self.assertNotIn(_hits_key(key), self.client._expires)


if __name__ == "__main__":
    unittest.main()
