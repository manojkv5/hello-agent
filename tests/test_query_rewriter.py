import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.rag.query_rewriter import _REWRITE_HINT, rewrite_query


def _llm_returning(content=None, error=None):
    llm = MagicMock()
    if error is not None:
        llm.invoke.side_effect = error
    else:
        llm.invoke.return_value = SimpleNamespace(content=content)
    return llm


class QueryRewriterTests(unittest.TestCase):
    def test_rewrite_hint_is_domain_aware_and_focused(self):
        hint = _REWRITE_HINT.content.lower()
        self.assertIn("discounts", hint)
        self.assertIn("premium", hint)
        self.assertIn("coverage", hint)
        self.assertIn("deductible", hint)
        self.assertIn("payment", hint)
        self.assertIn("focused", hint)
        self.assertNotIn("305.66", hint)

    def test_normal_question_is_rewritten(self):
        rewritten = "safe driver discount included auto insurance quote"
        with patch(
            "app.services.rag.query_rewriter._llm",
            _llm_returning(rewritten),
        ):
            result = rewrite_query("Is Safe Driver included in my insurance?")
        self.assertEqual(result, rewritten)
        self.assertNotEqual(result, "Is Safe Driver included in my insurance?")

    def test_original_intent_is_preserved(self):
        with patch(
            "app.services.rag.query_rewriter._llm",
            _llm_returning("collision coverage deductible auto insurance quote"),
        ):
            result = rewrite_query("What is my collision coverage?")
        self.assertIn("collision", result.lower())
        self.assertIn("coverage", result.lower())

    def test_llm_failure_falls_back_to_original_query(self):
        original = "What reward do I receive for maintaining a good payment history?"
        with patch(
            "app.services.rag.query_rewriter._llm",
            _llm_returning(error=RuntimeError("openai unavailable")),
        ):
            result = rewrite_query(original)
        self.assertEqual(result, original)

    def test_empty_llm_response_falls_back_to_original_query(self):
        original = "Responsible Payment Discount"
        with patch(
            "app.services.rag.query_rewriter._llm",
            _llm_returning("   "),
        ):
            result = rewrite_query(original)
        self.assertEqual(result, original)


if __name__ == "__main__":
    unittest.main()
