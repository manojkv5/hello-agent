import logging
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.observability.chat_metrics import (
    log_hybrid_metrics,
    log_llm_context,
    log_llm_metrics,
    log_metric,
    record_answer_quality,
    record_hybrid,
    record_kb_search,
    record_llm_call,
    record_llm_context,
    record_question,
    reset_chat_metrics,
    start_chat_metrics,
)


class ChatMetricsTests(unittest.TestCase):
    def test_cache_metric_line_format(self):
        log = logging.getLogger("tests.chat_metrics.cache")
        with self.assertLogs(log, level="INFO") as logs:
            log_metric(
                "cache",
                log=log,
                status="HIT",
                similarity=0.9412,
                lookup_ms=12.34,
                skipped_retrieval=True,
                skipped_llm_generation=True,
            )
        joined = "\n".join(logs.output)
        self.assertIn("1. SEMANTIC CACHE", joined)
        self.assertIn("status: HIT", joined)
        self.assertIn("similarity: 0.9412", joined)
        self.assertIn("lookup_ms: 12.3 ms", joined)
        self.assertIn("skipped_retrieval: true", joined)

    def test_llm_tokens_n_a_when_missing(self):
        start_chat_metrics()
        record_llm_call(None, 10.0)
        with self.assertLogs("app.observability.chat_metrics", level="INFO") as logs:
            log_llm_metrics()
        joined = "\n".join(logs.output)
        self.assertIn("6. LLM GENERATION", joined)
        self.assertIn("calls: 1", joined)
        self.assertIn("latency_ms: 10.0 ms", joined)
        self.assertIn("prompt_tokens: n/a", joined)

    def test_hybrid_aggregates_under_request_context(self):
        start_chat_metrics()
        record_hybrid(
            vector_hits=2,
            vector_ms=1.0,
            keyword_hits=3,
            keyword_ms=2.0,
            rrf_candidates=4,
            rrf_ms=0.5,
        )
        with self.assertLogs("app.observability.chat_metrics", level="INFO") as logs:
            log_hybrid_metrics()
        joined = "\n".join(logs.output)
        self.assertIn("3. HYBRID RETRIEVAL", joined)
        self.assertIn("vector_hits: 2", joined)
        self.assertIn("keyword_hits: 3", joined)
        self.assertIn("4. RRF FUSION", joined)
        self.assertIn("rrf_candidates: 4", joined)

    def test_llm_context_prints_question_rewrite_and_chunks(self):
        start_chat_metrics()
        record_question("What is my personal property coverage?")
        record_llm_context(
            rewritten_query="personal property coverage limit",
            search_queries=["personal property coverage limit", "personal belongings limit"],
            chunks=[
                {
                    "source": "quote.pdf",
                    "chunk_index": 6,
                    "content": "personal property $ 595, 149 included",
                }
            ],
        )
        with self.assertLogs("app.observability.chat_metrics", level="INFO") as logs:
            log_llm_context()
        joined = "\n".join(logs.output)
        self.assertIn("7. LLM CONTEXT", joined)
        self.assertIn("question: What is my personal property coverage?", joined)
        self.assertIn("rewritten_query: personal property coverage limit", joined)
        self.assertIn("chunks_sent: 1", joined)
        self.assertIn("personal property $ 595, 149 included", joined)

    def test_judge_metric_records_answer_quality_and_kb_search_count(self):
        start_chat_metrics()
        try:
            record_kb_search()
            log_metric("judge", final_judge_decision="FAIL")
            from app.observability.chat_metrics import current

            metrics = current()
            self.assertEqual(metrics.answer_quality, "FAIL")
            self.assertEqual(metrics.kb_search_calls, 1)
            record_answer_quality("PASS")
            self.assertEqual(current().answer_quality, "PASS")
        finally:
            reset_chat_metrics()


if __name__ == "__main__":
    unittest.main()
