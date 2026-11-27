import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents import chat_agent
from app.services.profile_result_formatter import (
    DENIED_MESSAGE,
    format_profile_tool_result,
    strip_sql_from_user_text,
)


class ProfileResultFormatterTests(unittest.TestCase):
    def test_success_displays_authorized_profile_fields_only(self):
        payload = json.dumps(
            {
                "success": True,
                "columns": ["user_id", "full_name", "email", "role"],
                "rows": [
                    {
                        "user_id": "mary",
                        "full_name": "Mary",
                        "email": "mary@example.com",
                        "role": "APPROVER",
                        "ssn": "should-not-display",
                    }
                ],
            }
        )
        text = format_profile_tool_result(payload)
        self.assertIn("Account profile:", text)
        self.assertIn("user_id: mary", text)
        self.assertIn("full_name: Mary", text)
        self.assertIn("email: mary@example.com", text)
        self.assertIn("role: APPROVER", text)
        self.assertNotIn("ssn", text.casefold())
        self.assertNotIn("should-not-display", text)
        self.assertNotIn("SELECT", text)
        self.assertNotIn("```", text)

    def test_authorized_ssn_is_shown_when_returned(self):
        payload = json.dumps(
            {
                "success": True,
                "columns": ["user_id", "ssn"],
                "rows": [{"user_id": "mary", "ssn": "returned-by-tool"}],
            }
        )
        text = format_profile_tool_result(payload)
        self.assertIn("ssn: returned-by-tool", text)
        self.assertNotIn("SELECT", text)

    def test_denied_request_does_not_fabricate_fields(self):
        payload = json.dumps({"success": False, "error": "Access denied."})
        text = format_profile_tool_result(payload)
        self.assertEqual(text, DENIED_MESSAGE)
        self.assertNotIn("SELECT", text)
        self.assertNotIn("@", text)
        self.assertNotIn("EMPLOYEE", text)
        self.assertNotIn("APPROVER", text)
        self.assertNotIn("ssn", text.casefold())

    def test_invalid_payload_is_safe(self):
        text = format_profile_tool_result("not-json")
        self.assertNotIn("SELECT", text)
        self.assertNotIn("john@", text)


class StripSqlFromAnswerTests(unittest.TestCase):
    def test_sql_fence_is_removed_from_final_answer(self):
        text = (
            "Here is your profile.\n"
            "```sql\n"
            "SELECT user_id, email FROM public.users;\n"
            "```\n"
            "Account profile:\n"
            "- email: mary@example.com\n"
        )
        cleaned = strip_sql_from_user_text(text)
        self.assertIn("Account profile:", cleaned)
        self.assertIn("email: mary@example.com", cleaned)
        self.assertNotIn("SELECT", cleaned)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("public.users", cleaned)

    def test_bare_select_is_removed(self):
        text = (
            "SELECT user_id FROM public.users WHERE user_id = %s;\n"
            "Account profile:\n- user_id: john\n"
        )
        cleaned = strip_sql_from_user_text(text)
        self.assertIn("user_id: john", cleaned)
        self.assertNotIn("SELECT", cleaned)
        self.assertNotIn("public.users", cleaned)


class ProfileToolFinalAnswerTests(unittest.TestCase):
    def test_profile_tool_result_is_used_as_final_answer(self):
        messages = [
            HumanMessage(content="show my profile data"),
            AIMessage(content="", tool_calls=[{"name": "query_user_profile", "args": {}, "id": "1"}]),
            ToolMessage(
                content="Account profile:\n- email: mary@example.com",
                name="query_user_profile",
                tool_call_id="1",
            ),
        ]
        reply = chat_agent._reply_from_profile_tool(messages)
        self.assertEqual(reply, "Account profile:\n- email: mary@example.com")
        self.assertNotIn("SELECT", reply)

    def test_math_tool_does_not_short_circuit(self):
        messages = [
            HumanMessage(content="add 1 and 2"),
            ToolMessage(content="3", name="add", tool_call_id="1"),
        ]
        self.assertIsNone(chat_agent._reply_from_profile_tool(messages))

    def test_visible_assistant_text_strips_sql(self):
        message = AIMessage(
            content="```sql\nSELECT * FROM public.users;\n```\nAccount profile:\n- role: EMPLOYEE"
        )
        text = chat_agent._visible_assistant_text(message)
        self.assertIn("role: EMPLOYEE", text)
        self.assertNotIn("SELECT", text)
        self.assertNotIn("```", text)


class ChatProfileHintTests(unittest.TestCase):
    def test_tool_hint_forbids_sql_in_user_facing_answer(self):
        hint = chat_agent._TOOL_HINT.content.casefold()
        self.assertIn("never include sql", hint)
        self.assertIn("query_user_profile", hint)
        self.assertIn("do not invent extra profile fields", hint)
        self.assertIn("do not fabricate", hint)
        self.assertIn("unless the tool actually returned them", hint)
        self.assertIn("do not narrow it to a single field", hint)
        self.assertIn("every returned column", hint)
        self.assertNotIn("employee", hint)
        self.assertNotIn("approver", hint)


if __name__ == "__main__":
    unittest.main()
