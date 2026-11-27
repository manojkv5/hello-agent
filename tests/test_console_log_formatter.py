import asyncio
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.security.console_log_formatter import (
    record_console_event,
    render_console_report,
    render_request_summary,
    tool_execution_status,
)
from app.security.auth_logging import log_auth_event


class RenderConsoleReportTests(unittest.TestCase):
    def test_groups_john_allow_into_sections(self):
        report = render_console_report(
            "req-john",
            [
                ("AUTH_USER", {"user_id": "john", "role": "EMPLOYEE", "is_active": "True"}),
                (
                    "AUTH_PERMISSIONS",
                    {
                        "user_id": "john",
                        "role": "EMPLOYEE",
                        "permitted_tools": "add:LOCAL,multiply:LOCAL",
                        "decision": "ALLOW_PROFILE",
                    },
                ),
                (
                    "GRAPH_PROFILE",
                    {
                        "graph_cache": "HIT",
                        "bound_tools": "add,multiply",
                        "permission_profile": "add:LOCAL,multiply:LOCAL",
                    },
                ),
                (
                    "THREAD_ACCESS_ALLOWED",
                    {
                        "requester_user_id": "john",
                        "thread_id": "john-thread",
                        "owner_user_id": "john",
                        "decision": "ALLOW",
                    },
                ),
                (
                    "TOOL_EXECUTION",
                    {
                        "tool_name": "add",
                        "source": "LOCAL",
                        "decision": "ALLOW",
                        "duration_ms": "1.5",
                        "result": "success",
                    },
                ),
                (
                    "REQUEST_COMPLETE",
                    {
                        "user_id": "john",
                        "thread_id": "john-thread",
                        "result": "success",
                        "duration_ms": "42.0",
                    },
                ),
            ],
        )
        self.assertNotIn("REQUEST START", report)
        self.assertIn("1. USER AUTHENTICATION", report)
        self.assertIn("2. TOOL PERMISSIONS", report)
        self.assertIn("3. GRAPH PROFILE", report)
        self.assertIn("4. CONVERSATION SECURITY", report)
        self.assertIn("5. TOOL EXECUTION", report)
        self.assertEqual(report.count("REQUEST SUMMARY"), 1)
        self.assertNotIn("6. REQUEST SUMMARY", report)
        self.assertIn("req-john", report)
        self.assertIn("john", report)
        self.assertIn("EMPLOYEE", report)
        self.assertIn("add (LOCAL)", report)
        self.assertIn("HIT", report)
        self.assertIn("john-thread", report)
        self.assertIn("ALLOW", report)
        self.assertIn("SUCCESS", report)
        self.assertNotIn("args=", report)
        self.assertNotIn("password", report.lower())

    def test_john_denied_subtract_shows_deny(self):
        report = render_console_report(
            "req-deny",
            [
                ("AUTH_USER", {"user_id": "john", "role": "EMPLOYEE", "is_active": "True"}),
                (
                    "TOOL_AUTH_DENIED",
                    {
                        "user_id": "john",
                        "role": "EMPLOYEE",
                        "tool_name": "subtract",
                        "source": "MCP",
                        "decision": "DENY",
                        "reason": "tool_not_permitted",
                    },
                ),
            ],
        )
        self.assertIn("DENY", report)
        self.assertIn("subtract", report)
        self.assertIn("MCP", report)
        self.assertIn("DENIED", report)
        self.assertNotIn("not evaluated", report)

    def test_no_tool_is_not_requested_not_failed(self):
        events = [
            ("AUTH_USER", {"user_id": "john", "role": "EMPLOYEE", "is_active": "True"}),
            (
                "REQUEST_COMPLETE",
                {"user_id": "john", "thread_id": "t-1", "result": "success"},
            ),
        ]
        self.assertEqual(tool_execution_status(events), "NOT_REQUESTED")
        report = render_console_report("cid", events, total_ms=1200.4, llm_calls=1)
        self.assertIn("NOT_REQUESTED", report)
        self.assertRegex(report, r"Execution status\s+SUCCESS")
        self.assertRegex(report, r"Answer quality\s+NOT_EVALUATED")
        self.assertRegex(report, r"Overall status\s+SUCCESS")
        self.assertNotRegex(report, r"Overall status\s+FAILED")
        self.assertIn("1200.4 ms", report)
        self.assertIn("LLM calls", report)
        self.assertNotIn("42.0", report)

    def test_judge_fail_does_not_report_overall_success(self):
        events = [
            ("AUTH_USER", {"user_id": "john", "role": "EMPLOYEE", "is_active": "True"}),
            ("REQUEST_COMPLETE", {"user_id": "john", "thread_id": "t-1", "result": "success"}),
        ]
        summary = render_request_summary(
            "cid",
            events,
            total_ms=40620.6,
            llm_calls=4,
            answer_quality="FAIL",
            kb_search_calls=1,
        )
        self.assertRegex(summary, r"Execution status\s+SUCCESS")
        self.assertRegex(summary, r"Answer quality\s+FAIL")
        self.assertRegex(summary, r"Overall status\s+FAILED")
        self.assertNotRegex(summary, r"Overall status\s+SUCCESS")
        self.assertRegex(summary, r"Application tools\s+NOT_REQUESTED")
        self.assertIn("search_knowledge_base", summary)
        self.assertIn("SUCCESS (1 search_knowledge_base)", summary)

    def test_summary_identity_comes_from_trusted_context(self):
        from app import identity

        user_token = identity.current_user.set(
            {"user_id": "john", "role": "EMPLOYEE", "is_active": True}
        )
        thread_token = identity.current_thread_id.set("trusted-thread")
        try:
            summary = render_request_summary("cid", [], total_ms=10, llm_calls=1)
        finally:
            identity.current_user.reset(user_token)
            identity.current_thread_id.reset(thread_token)
        self.assertIn("john", summary)
        self.assertIn("EMPLOYEE", summary)
        self.assertIn("trusted-thread", summary)
        self.assertRegex(summary, r"Authentication\s+ACTIVE")

    def test_successful_tool_status(self):
        events = [
            (
                "TOOL_EXECUTION",
                {
                    "tool_name": "add",
                    "source": "LOCAL",
                    "decision": "ALLOW",
                    "result": "success",
                },
            )
        ]
        self.assertEqual(tool_execution_status(events), "SUCCESS")
        report = render_console_report("cid", events, total_ms=50)
        self.assertIn("SUCCESS", report)
        self.assertNotRegex(report, r"Overall status\s+FAILED")

    def test_denied_tool_status(self):
        events = [
            (
                "TOOL_AUTH_DENIED",
                {
                    "tool_name": "subtract",
                    "source": "MCP",
                    "decision": "DENY",
                    "reason": "tool_not_permitted",
                }
            )
        ]
        self.assertEqual(tool_execution_status(events), "DENIED")
        report = render_console_report("cid", events, total_ms=10)
        self.assertIn("DENIED", report)
        self.assertRegex(report, r"Overall status\s+FAILED")

    def test_failed_tool_status(self):
        events = [
            (
                "TOOL_EXECUTION",
                {
                    "tool_name": "add",
                    "source": "LOCAL",
                    "decision": "ALLOW",
                    "result": "failure",
                },
            )
        ]
        self.assertEqual(tool_execution_status(events), "FAILED")
        report = render_console_report("cid", events, total_ms=10)
        self.assertIn("FAILED", report)

    def test_summary_uses_http_duration_not_agent_duration(self):
        events = [
            (
                "REQUEST_COMPLETE",
                {
                    "user_id": "john",
                    "thread_id": "t-1",
                    "result": "success",
                    "duration_ms": "42.0",
                },
            )
        ]
        summary = render_request_summary("cid", events, total_ms=3059.9, llm_calls=2)
        self.assertIn("3059.9 ms", summary)
        self.assertNotIn("42.0", summary)
        self.assertEqual(summary.count("REQUEST SUMMARY"), 1)

    def test_does_not_include_skipped_sensitive_fields(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            record_console_event(
                "TOOL_EXECUTION",
                {
                    "tool_name": "add",
                    "source": "LOCAL",
                    "decision": "ALLOW",
                    "args": "{'a': 2, 'b': 3}",
                    "question": "secret question",
                },
                "cid-1",
            )
        text = captured.getvalue()
        self.assertNotIn("secret question", text)
        self.assertNotIn("args", text)
        self.assertIn("add", text)


class ConcurrentBufferTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_requests_keep_separate_buffers(self):
        from app.security.console_log_formatter import _buffer

        async def fill(cid: str, user: str) -> set[str]:
            record_console_event(
                "AUTH_USER", {"user_id": user, "role": "EMPLOYEE"}, cid
            )
            await asyncio.sleep(0.02)
            record_console_event(
                "GRAPH_PROFILE",
                {"graph_cache": "HIT", "user_id": user, "bound_tools": "add"},
                cid,
            )
            buf = _buffer.get()
            self.assertIsNotNone(buf)
            self.assertEqual(buf.correlation_id, cid)
            return {fields.get("user_id") for _event, fields in buf.events}

        john_users, mary_users = await asyncio.gather(
            fill("cid-john", "john"),
            fill("cid-mary", "mary"),
        )
        self.assertEqual(john_users, {"john"})
        self.assertEqual(mary_users, {"mary"})


class StructuredLoggerPreservedTests(unittest.TestCase):
    def test_log_auth_event_still_emits_event_lines(self):
        with self.assertLogs("app.security.auth", level="INFO") as captured:
            log_auth_event(
                "THREAD_ACCESS_ALLOWED",
                requester_user_id="john",
                thread_id="john-thread",
                owner_user_id="john",
                decision="ALLOW",
            )
        output = "\n".join(captured.output)
        self.assertIn("event=THREAD_ACCESS_ALLOWED", output)
        self.assertIn("correlation_id=", output)
        self.assertIn("thread_id=john-thread", output)


if __name__ == "__main__":
    unittest.main()
