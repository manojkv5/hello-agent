import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage

from app.agents.document_question import is_document_question, last_user_question


class DocumentQuestionClassifierTests(unittest.TestCase):
    def test_coverage_questions_require_retrieval(self):
        self.assertTrue(
            is_document_question("What is my family liability coverage limit?")
        )

    def test_deductible_questions_require_retrieval(self):
        self.assertTrue(
            is_document_question(
                "What are all the deductibles listed under my homeowners insurance coverage?"
            )
        )

    def test_general_questions_do_not_require_retrieval(self):
        self.assertFalse(is_document_question("Hello, how are you?"))
        self.assertFalse(is_document_question("What is the capital of France?"))

    def test_math_questions_do_not_require_retrieval(self):
        self.assertFalse(is_document_question("What is 12 multiplied by 8?"))
        self.assertFalse(is_document_question("Please subtract 3 from 10."))

    def test_last_user_question_reads_human_message(self):
        text = last_user_question(
            [HumanMessage(content="older"), HumanMessage(content="What is my premium?")]
        )
        self.assertEqual(text, "What is my premium?")


if __name__ == "__main__":
    unittest.main()
