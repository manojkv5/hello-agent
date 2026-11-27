import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.account_profile_question import is_account_profile_question
from app.agents.document_question import is_document_question


class AccountProfileQuestionTests(unittest.TestCase):
    def test_profile_requests_are_detected(self):
        self.assertTrue(is_account_profile_question("Show me my profile"))
        self.assertTrue(is_account_profile_question("show me my profile data"))
        self.assertTrue(is_account_profile_question("What is my email?"))
        self.assertTrue(is_account_profile_question("Show my account details"))
        self.assertTrue(is_account_profile_question("What is my role?"))
        self.assertTrue(is_account_profile_question("Show my SSN"))
        self.assertTrue(
            is_account_profile_question(
                "What information do you have about my account?"
            )
        )

    def test_unrelated_questions_are_not_profile(self):
        self.assertFalse(is_account_profile_question("What is LangGraph?"))
        self.assertFalse(is_account_profile_question("Add 2 and 3"))
        self.assertFalse(is_account_profile_question("Create a purchase order for $3,000"))
        self.assertFalse(is_account_profile_question("What is the capital of France?"))

    def test_profile_is_not_confused_with_policy_substring(self):
        self.assertTrue(is_account_profile_question("Show me my profile"))
        self.assertFalse(is_account_profile_question("Tell me a story"))

    def test_mixed_insurance_account_wording_is_still_a_document_question(self):
        mixed = "Show me my account details from the insurance proposal"
        self.assertTrue(is_document_question(mixed))
        self.assertTrue(is_account_profile_question(mixed))
