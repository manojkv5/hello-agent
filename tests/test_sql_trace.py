import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app import identity
from app.observability.sql_trace import (
    log_sql_sent_to_database,
    mask_param,
    mask_params,
    sanitize_sql,
)
from app.services.text_to_sql_service import answer_profile_question, run_authorized_sql

TRACE = "app.observability.sql_trace"
JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
MARY = {"user_id": "mary", "full_name": "Mary", "role": "APPROVER"}
PROFILE_SQL = "SELECT user_id, full_name, email, ssn FROM public.users"
CURRENT_SETTING_SQL = (
    "SELECT user_id, email FROM public.users "
    "WHERE user_id = current_setting('app.current_user_id')::uuid"
)
FAKE_SSN = "123-45-6789"


def _db_configured() -> bool:
    return all(
        os.getenv(name, "").strip()
        for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    )


def _joined(captured) -> str:
    return "\n".join(captured.output)


class SqlTraceSanitizeTests(unittest.TestCase):
    def test_sensitive_parameters_are_masked(self):
        self.assertEqual(mask_param(FAKE_SSN), "[REDACTED]")
        self.assertEqual(mask_param("sk-secret-example"), "[REDACTED]")
        self.assertEqual(mask_param("john"), "john")
        self.assertIn("[REDACTED]", mask_params((FAKE_SSN, "john")))
        self.assertIn("john", mask_params((FAKE_SSN, "john")))

    def test_sql_literal_ssn_is_redacted_in_logs_only(self):
        sql = f"SELECT ssn FROM public.users WHERE ssn = '{FAKE_SSN}'"
        logged = sanitize_sql(sql)
        self.assertNotIn(FAKE_SSN, logged)
        self.assertIn("[REDACTED]", logged)
        self.assertIn("ssn", logged.casefold())

    def test_sent_sql_log_masks_sensitive_params(self):
        with self.assertLogs(TRACE, level="INFO") as captured:
            log_sql_sent_to_database(
                "SELECT user_id FROM public.users WHERE user_id = %s",
                (FAKE_SSN,),
            )
        text = _joined(captured)
        self.assertIn("SQL SENT TO DATABASE", text)
        self.assertNotIn(FAKE_SSN, text)
        self.assertIn("[REDACTED]", text)


class SqlTracePipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_generated_sql_is_logged(self):
        generated = "SELECT user_id, email FROM public.users"
        with identity.use_user(MARY), patch(
            "app.services.text_to_sql_service.generate_sql",
            new_callable=AsyncMock,
            return_value=generated,
        ), patch(
            "app.services.text_to_sql_service.run_authorized_sql",
            return_value={"success": True, "columns": ["user_id"], "rows": []},
        ), self.assertLogs(TRACE, level="INFO") as captured:
            await answer_profile_question("what is my email?")
        text = _joined(captured)
        self.assertIn("LLM GENERATED SQL", text)
        self.assertIn(generated, text)

    async def test_rejected_sql_logs_not_executed(self):
        with identity.use_user(MARY), patch(
            "app.services.text_to_sql_service.generate_sql",
            new_callable=AsyncMock,
            return_value=CURRENT_SETTING_SQL,
        ), self.assertLogs(TRACE, level="INFO") as captured:
            payload = json.loads(await answer_profile_question("what is my profile?"))
        text = _joined(captured)
        self.assertFalse(payload["success"])
        self.assertIn("LLM GENERATED SQL", text)
        self.assertIn("DATABASE EXECUTION: NOT EXECUTED", text)
        self.assertNotIn("SQL SENT TO DATABASE", text)
        self.assertIn("SqlValidationError", text)


@unittest.skipUnless(_db_configured(), "PostgreSQL environment is not configured")
class LiveSqlTraceTests(unittest.TestCase):
    def test_executed_sql_is_logged_without_result_ssn(self):
        with identity.use_user(MARY), self.assertLogs(TRACE, level="INFO") as captured:
            result = run_authorized_sql(PROFILE_SQL)
        text = _joined(captured)
        self.assertIn("SQL AFTER SECURITY REWRITE", text)
        self.assertIn("SQL SENT TO DATABASE", text)
        self.assertIn("DATABASE EXECUTION", text)
        self.assertIn("outcome: SUCCESS", text)
        self.assertIn("%s", text)
        self.assertIn("params:", text)
        self.assertIn("mary", text)
        ssn = (result.get("rows") or [{}])[0].get("ssn")
        if ssn:
            self.assertNotIn(str(ssn), text)
        self.assertNotIn("FAKE_SSN", text)

    def test_john_executed_sql_log_has_no_ssn_value(self):
        with identity.use_user(JOHN), self.assertLogs(TRACE, level="INFO") as captured:
            result = run_authorized_sql(PROFILE_SQL)
        text = _joined(captured)
        self.assertIn("SQL SENT TO DATABASE", text)
        self.assertTrue(result["rows"])
        self.assertNotIn("ssn", {name.casefold() for name in result["columns"]})
        for row in result["rows"]:
            for value in row.values():
                if isinstance(value, str) and len(value) >= 9 and "-" in value:
                    self.assertNotIn(value, text)


if __name__ == "__main__":
    unittest.main()
