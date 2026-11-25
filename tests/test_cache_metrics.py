import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cache import metrics
from app.cache.metrics import (
    ANSWER_LLM_AVOIDED_KEY,
    HITS_KEY,
    LOOKUPS_KEY,
    RAG_AVOIDED_KEY,
    hit_rate_percent,
    log_metrics_summary,
    read_metrics,
    record_avoided_generation,
    record_lookup,
)
from tests.test_semantic_cache import FakeValkey


class HitRateTests(unittest.TestCase):
    def test_hit_rate_is_zero_without_lookups(self):
        self.assertEqual(hit_rate_percent(0, 0), 0.0)

    def test_hit_rate_percentage(self):
        self.assertAlmostEqual(hit_rate_percent(4, 1), 25.0)
        self.assertAlmostEqual(hit_rate_percent(2, 2), 100.0)


class MetricsCounterTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeValkey()

    def test_lookups_hits_misses_and_hit_rate(self):
        record_lookup(self.client, hit=True, similarity=0.95, entry_hit_count=1)
        record_lookup(self.client, hit=False)
        record_lookup(self.client, hit=True, similarity=0.91, entry_hit_count=2)
        stats = read_metrics(self.client)
        self.assertEqual(stats["lookups"], 3)
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 1)
        self.assertAlmostEqual(hit_rate_percent(stats["lookups"], stats["hits"]), 200.0 / 3)

    def test_avoided_generation_counts_rag_and_answer_llm_not_embeddings(self):
        record_avoided_generation(self.client)
        record_avoided_generation(self.client)
        stats = read_metrics(self.client)
        self.assertEqual(stats["rag_calls_avoided"], 2)
        self.assertEqual(stats["answer_llm_calls_avoided"], 2)
        self.assertEqual(stats["lookups"], 0)

    def test_metrics_use_dedicated_namespace(self):
        record_lookup(self.client, hit=True)
        record_avoided_generation(self.client)
        keys = set(self.client._data)
        self.assertTrue(all(key.startswith("hello-agent:semantic-cache:metrics:") for key in keys))
        self.assertIn(LOOKUPS_KEY, keys)
        self.assertIn(HITS_KEY, keys)
        self.assertIn(RAG_AVOIDED_KEY, keys)
        self.assertIn(ANSWER_LLM_AVOIDED_KEY, keys)
        self.assertTrue(all(":metrics:" in key for key in keys))

    def test_concurrent_increments_do_not_lose_counts(self):
        errors = []

        def bump():
            try:
                record_lookup(self.client, hit=True)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=bump) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        stats = read_metrics(self.client)
        self.assertEqual(stats["lookups"], 20)
        self.assertEqual(stats["hits"], 20)

    def test_metrics_failure_does_not_raise(self):
        self.client.fail = True
        record_lookup(self.client, hit=True)
        record_avoided_generation(self.client)
        self.assertEqual(read_metrics(self.client), {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "rag_calls_avoided": 0,
            "answer_llm_calls_avoided": 0,
        })

    def test_summary_is_logged_every_n_lookups_not_each_request(self):
        with patch.object(metrics, "metrics_log_every", return_value=3):
            record_lookup(self.client, hit=True)
            record_lookup(self.client, hit=False)
            with self.assertLogs("app.cache.metrics", level="INFO") as logs:
                record_lookup(self.client, hit=True)
        joined = "\n".join(logs.output)
        self.assertEqual(joined.count("semantic cache metrics lookups="), 1)
        self.assertIn("lookups=3", joined)
        self.assertIn("hits=2", joined)
        self.assertIn("misses=1", joined)
        self.assertIn("hit_rate=", joined)

    def test_log_metrics_summary_format(self):
        record_lookup(self.client, hit=True)
        record_avoided_generation(self.client)
        with self.assertLogs("app.cache.metrics", level="INFO") as logs:
            log_metrics_summary(self.client)
        line = logs.output[-1]
        self.assertIn("rag_calls_avoided=1", line)
        self.assertIn("answer_llm_calls_avoided=1", line)


if __name__ == "__main__":
    unittest.main()
