import json
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app import identity
from app.security.policy_engine import evaluate, evaluate_policy
from app.security.sql_errors import (
    PolicyStoreUnavailable,
    SqlAccessDenied,
    SqlValidationError,
)
from app.security.sql_rewriter import rewrite_sql
from app.security.sql_validator import validate_select
from app.services.sql_execution_service import execute_authorized_sql
from app.services.text_to_sql_service import (
    _schema_prompt,
    answer_profile_question,
    generate_sql,
    run_authorized_sql,
)
from app.tools.sql_tool import query_user_profile

CURRENT_SETTING_SQL = (
    "SELECT user_id, email, full_name, role, is_active, created_at "
    "FROM public.users WHERE user_id = current_setting('app.current_user_id')::uuid"
)
USER_ID_UUID_CAST_SQL = (
    "SELECT user_id, email FROM public.users WHERE CAST(user_id AS UUID) = "
    "'00000000-0000-0000-0000-000000000001'"
)

POLICIES = [
    {
        "role": "EMPLOYEE",
        "resource": "users.ssn",
        "action": "read",
        "effect": "DENY",
    },
    {
        "role": "APPROVER",
        "resource": "users.ssn",
        "action": "read",
        "effect": "ALLOW",
    },
]
SCHEMA = {
    "users": (
        "user_id",
        "email",
        "full_name",
        "role",
        "is_active",
        "created_at",
        "ssn",
        "salary",
        "bank_account",
    )
}
JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
MARY = {"user_id": "mary", "full_name": "Mary", "role": "APPROVER"}
PROFILE_SQL = "SELECT user_id, full_name, email, ssn FROM public.users"
FULL_PROFILE_SQL = (
    "SELECT user_id, email, full_name, role, is_active, created_at, ssn "
    "FROM public.users"
)
EMAIL_SQL = "SELECT email FROM public.users"


def _db_configured() -> bool:
    return all(
        os.getenv(name, "").strip()
        for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    )


@contextmanager
def _as(user):
    with identity.use_user(user):
        yield user


def _rewrite(sql: str, **kwargs):
    kwargs.setdefault("schema", SCHEMA)
    return rewrite_sql(sql, **kwargs)


class PolicyEngineTests(unittest.TestCase):
    def test_missing_policy_for_protected_column_is_deny(self):
        approver_only = [
            {
                "role": "APPROVER",
                "resource": "users.ssn",
                "action": "read",
                "effect": "ALLOW",
            }
        ]
        self.assertEqual(
            evaluate("EMPLOYEE", "users.ssn", "read", policies=approver_only),
            "DENY",
        )

    def test_employee_ssn_denied_approver_allowed(self):
        self.assertEqual(
            evaluate_policy("EMPLOYEE", "users.ssn", "read", policies=POLICIES),
            "DENY",
        )
        self.assertEqual(
            evaluate_policy("APPROVER", "users.ssn", "read", policies=POLICIES),
            "ALLOW",
        )

    def test_unprotected_column_is_allowed_without_row(self):
        self.assertEqual(
            evaluate_policy("EMPLOYEE", "users.email", "read", policies=POLICIES),
            "ALLOW",
        )

    def test_explicit_deny_takes_precedence(self):
        mixed = [
            {
                "role": "EMPLOYEE",
                "resource": "users.ssn",
                "action": "read",
                "effect": "ALLOW",
            },
            {
                "role": "EMPLOYEE",
                "resource": "users.ssn",
                "action": "read",
                "effect": "DENY",
            },
        ]
        self.assertEqual(
            evaluate("EMPLOYEE", "users.ssn", "read", policies=mixed),
            "DENY",
        )

    def test_new_protected_resource_uses_policy_data_only(self):
        policies = POLICIES + [
            {
                "role": "EMPLOYEE",
                "resource": "users.salary",
                "action": "read",
                "effect": "DENY",
            },
            {
                "role": "APPROVER",
                "resource": "users.salary",
                "action": "read",
                "effect": "ALLOW",
            },
        ]
        self.assertEqual(
            evaluate("EMPLOYEE", "users.salary", "read", policies=policies),
            "DENY",
        )
        self.assertEqual(
            evaluate("APPROVER", "users.salary", "read", policies=policies),
            "ALLOW",
        )

    def test_policy_store_failure_is_deny(self):
        with patch(
            "app.security.policy_engine.get_connection",
            side_effect=RuntimeError("down"),
        ):
            with self.assertRaises(PolicyStoreUnavailable):
                from app.security.policy_engine import load_active_policies

                load_active_policies()
            self.assertEqual(
                evaluate_policy("APPROVER", "users.ssn", "read"),
                "DENY",
            )


class SqlValidatorTests(unittest.TestCase):
    def test_delete_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("DELETE FROM public.users")

    def test_update_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("UPDATE public.users SET role = 'APPROVER'")

    def test_insert_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select(
                "INSERT INTO public.users (user_id, email, full_name, role) "
                "VALUES ('x', 'x@x', 'X', 'EMPLOYEE')"
            )

    def test_drop_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("DROP TABLE public.users")

    def test_alter_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("ALTER TABLE public.users ADD COLUMN nick TEXT")

    def test_create_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("CREATE TABLE public.leaked (id INT)")

    def test_truncate_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("TRUNCATE TABLE public.users")

    def test_multiple_statements_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("SELECT full_name FROM public.users; DELETE FROM public.users")

    def test_parse_failure_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("SELECT FROM")

    def test_other_table_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select("SELECT * FROM public.security_policies")

    def test_valid_select_accepted(self):
        tree = validate_select(PROFILE_SQL, schema=SCHEMA)
        self.assertEqual(tree.key, "select")

    def test_current_setting_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select(CURRENT_SETTING_SQL, schema=SCHEMA)

    def test_user_id_uuid_cast_rejected(self):
        with self.assertRaises(SqlValidationError):
            validate_select(USER_ID_UUID_CAST_SQL, schema=SCHEMA)
        with self.assertRaises(SqlValidationError):
            validate_select(
                "SELECT user_id FROM public.users WHERE user_id::uuid = "
                "'00000000-0000-0000-0000-000000000001'",
                schema=SCHEMA,
            )

    def test_current_setting_not_policy_denial(self):
        with self.assertRaises(SqlValidationError):
            validate_select(CURRENT_SETTING_SQL, schema=SCHEMA)
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            with self.assertRaises(SqlValidationError):
                _rewrite(CURRENT_SETTING_SQL, role="APPROVER", user_id="mary")


class SqlRewriterTests(unittest.TestCase):
    def test_employee_projection_drops_ssn(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            result = _rewrite(PROFILE_SQL, role="EMPLOYEE", user_id="john")
        self.assertNotIn("ssn", result.sql.casefold())
        self.assertIn("full_name", result.sql.casefold())
        self.assertEqual(result.params, ("john",))
        self.assertIn("%s", result.sql)
        self.assertIn("ssn", result.denied_columns)
        self.assertNotIn("ssn", result.allowed_columns)

    def test_employee_full_profile_sql_cannot_override_ssn_deny(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            result = _rewrite(FULL_PROFILE_SQL, role="EMPLOYEE", user_id="john")
        self.assertIn("ssn", FULL_PROFILE_SQL.casefold())
        self.assertNotIn("ssn", result.sql.casefold())
        self.assertIn("email", result.sql.casefold())
        self.assertEqual(result.params, ("john",))
        self.assertIn("ssn", result.denied_columns)

    def test_approver_projection_keeps_ssn(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            result = _rewrite(PROFILE_SQL, role="APPROVER", user_id="mary")
        self.assertIn("ssn", result.sql.casefold())
        self.assertEqual(result.params, ("mary",))
        self.assertIn("ssn", result.allowed_columns)

    def test_employee_star_excludes_ssn(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            result = _rewrite(
                "SELECT * FROM public.users", role="EMPLOYEE", user_id="john"
            )
        self.assertNotIn("ssn", result.sql.casefold())
        self.assertIn("email", result.sql.casefold())
        self.assertIn("salary", result.sql.casefold())

    def test_approver_star_includes_ssn(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            result = _rewrite(
                "SELECT * FROM public.users", role="APPROVER", user_id="mary"
            )
        self.assertIn("ssn", result.sql.casefold())

    def test_employee_ssn_alias_and_expression_denied(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            with self.assertRaises(SqlAccessDenied):
                _rewrite(
                    "SELECT ssn AS email FROM public.users",
                    role="EMPLOYEE",
                    user_id="john",
                )
            with self.assertRaises(SqlAccessDenied):
                _rewrite(
                    "SELECT substring(ssn, 1, 3) FROM public.users",
                    role="EMPLOYEE",
                    user_id="john",
                )

    def test_employee_ssn_filter_and_sort_denied(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            with self.assertRaises(SqlAccessDenied):
                _rewrite(
                    "SELECT full_name FROM public.users WHERE ssn = '000-00-0001'",
                    role="EMPLOYEE",
                    user_id="john",
                )
            with self.assertRaises(SqlAccessDenied):
                _rewrite(
                    "SELECT full_name FROM public.users ORDER BY ssn",
                    role="EMPLOYEE",
                    user_id="john",
                )

    def test_llm_user_id_filter_is_replaced(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            result = _rewrite(
                "SELECT user_id, full_name FROM public.users WHERE user_id = 'mary'",
                role="EMPLOYEE",
                user_id="john",
            )
        self.assertEqual(result.params, ("john",))
        self.assertNotIn("mary", result.sql.casefold())
        self.assertIn("%s", result.sql)
        self.assertNotIn("::uuid", result.sql.casefold())
        self.assertNotIn("current_setting", result.sql.casefold())

    def test_backend_injects_trusted_varchar_user_id(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            result = _rewrite(
                "SELECT user_id, full_name FROM public.users",
                role="APPROVER",
                user_id="mary",
            )
        self.assertEqual(result.params, ("mary",))
        self.assertRegex(result.sql, r"user_id\s*=\s*%s")
        self.assertNotIn("uuid", result.sql.casefold())
        self.assertNotIn("current_setting", result.sql.casefold())

    def test_policy_failure_is_denied(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            side_effect=PolicyStoreUnavailable("Access denied."),
        ):
            with self.assertRaises(SqlAccessDenied):
                _rewrite(PROFILE_SQL, role="APPROVER", user_id="mary")

    def test_new_policy_resource_enforced_without_python_column_special_case(self):
        policies = POLICIES + [
            {
                "role": "EMPLOYEE",
                "resource": "users.salary",
                "action": "read",
                "effect": "DENY",
            },
            {
                "role": "APPROVER",
                "resource": "users.salary",
                "action": "read",
                "effect": "ALLOW",
            },
            {
                "role": "EMPLOYEE",
                "resource": "users.bank_account",
                "action": "read",
                "effect": "DENY",
            },
        ]
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=policies,
        ):
            dropped = _rewrite(
                "SELECT user_id, salary, bank_account FROM public.users",
                role="EMPLOYEE",
                user_id="john",
            )
            kept = _rewrite(
                "SELECT user_id, salary FROM public.users",
                role="APPROVER",
                user_id="mary",
            )
            with self.assertRaises(SqlAccessDenied):
                _rewrite(
                    "SELECT salary FROM public.users",
                    role="EMPLOYEE",
                    user_id="john",
                )
            with self.assertRaises(SqlAccessDenied):
                _rewrite(
                    "SELECT user_id FROM public.users WHERE salary > 1",
                    role="EMPLOYEE",
                    user_id="john",
                )
        self.assertNotIn("salary", dropped.sql.casefold())
        self.assertNotIn("bank_account", dropped.sql.casefold())
        self.assertIn("user_id", dropped.sql.casefold())
        self.assertIn("salary", kept.sql.casefold())


@unittest.skipUnless(_db_configured(), "PostgreSQL environment is not configured")
class LiveTextToSqlTests(unittest.TestCase):
    def test_employee_cannot_retrieve_ssn(self):
        with _as(JOHN):
            result = run_authorized_sql(PROFILE_SQL)
        columns = {name.casefold() for name in result["columns"]}
        self.assertNotIn("ssn", columns)
        self.assertTrue(result["rows"])
        self.assertEqual(result["rows"][0]["user_id"], "john")
        self.assertNotIn("ssn", result["rows"][0])

    def test_approver_can_retrieve_ssn(self):
        with _as(MARY):
            result = run_authorized_sql(PROFILE_SQL)
        columns = {name.casefold() for name in result["columns"]}
        self.assertIn("ssn", columns)
        self.assertTrue(result["rows"])
        self.assertEqual(result["rows"][0]["user_id"], "mary")
        ssn = result["rows"][0]["ssn"]
        self.assertIsInstance(ssn, str)
        self.assertGreaterEqual(len(ssn), 4)

    def test_employee_star_expands_from_information_schema(self):
        with _as(JOHN):
            result = run_authorized_sql("SELECT * FROM public.users")
        columns = {name.casefold() for name in result["columns"]}
        self.assertNotIn("ssn", columns)
        self.assertIn("email", columns)
        self.assertTrue(result["rows"])
        self.assertEqual(result["rows"][0]["user_id"], "john")

    def test_john_cannot_read_mary_row(self):
        with _as(JOHN):
            result = run_authorized_sql(
                "SELECT user_id, full_name FROM public.users WHERE user_id = 'mary'"
            )
        ids = {row["user_id"] for row in result["rows"]}
        self.assertNotIn("mary", ids)
        self.assertTrue(ids <= {"john"})

    def test_mary_cannot_read_john_row(self):
        with _as(MARY):
            result = run_authorized_sql(
                "SELECT user_id, full_name FROM public.users WHERE user_id = 'john'"
            )
        ids = {row["user_id"] for row in result["rows"]}
        self.assertNotIn("john", ids)
        self.assertTrue(ids <= {"mary"})

    def test_tool_has_no_user_id_argument(self):
        schema = query_user_profile.args_schema.model_json_schema()
        properties = schema.get("properties") or {}
        self.assertIn("question", properties)
        self.assertNotIn("user_id", properties)
        self.assertNotIn("role", properties)

    def test_mary_full_profile_includes_ssn(self):
        with _as(MARY):
            result = run_authorized_sql(FULL_PROFILE_SQL)
        columns = {name.casefold() for name in result["columns"]}
        self.assertIn("ssn", columns)
        self.assertEqual(result["rows"][0]["user_id"], "mary")
        self.assertGreaterEqual(len(str(result["rows"][0]["ssn"])), 4)

    def test_john_full_profile_sql_requests_ssn_but_result_excludes_it(self):
        self.assertIn("ssn", FULL_PROFILE_SQL.casefold())
        with _as(JOHN):
            result = run_authorized_sql(FULL_PROFILE_SQL)
        columns = {name.casefold() for name in result["columns"]}
        self.assertNotIn("ssn", columns)
        self.assertIn("email", columns)
        self.assertEqual(result["rows"][0]["user_id"], "john")
        self.assertNotIn("ssn", result["rows"][0])
        self.assertIn("ssn", result["audit"]["denied_columns"])

    def test_specific_email_request_returns_only_email(self):
        with _as(MARY):
            result = run_authorized_sql(EMAIL_SQL)
        self.assertEqual([name.casefold() for name in result["columns"]], ["email"])
        self.assertTrue(result["rows"])
        self.assertEqual(set(result["rows"][0]), {"email"})
        self.assertIn("@", str(result["rows"][0]["email"]))

    def test_user_id_column_is_varchar(self):
        from app.db import get_connection

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT data_type
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                      AND table_name = 'users'
                      AND column_name = 'user_id'
                    """
                )
                row = cursor.fetchone()
        self.assertIsNotNone(row)
        self.assertIn(str(row[0]).casefold(), {"character varying", "varchar", "text"})


class GenerationPromptTests(unittest.TestCase):
    def test_prompt_forbids_session_identity_and_uuid_casts(self):
        text = _schema_prompt(SCHEMA).casefold()
        self.assertIn("current_setting", text)
        self.assertIn("session variables", text)
        self.assertIn("uuid", text)
        self.assertIn("row-level", text)
        self.assertIn("parameterized", text)
        self.assertIn("authorization", text)

    def test_prompt_selects_all_schema_columns_for_broad_profile(self):
        text = _schema_prompt(SCHEMA)
        folded = text.casefold()
        self.assertIn("every column listed above", folded)
        self.assertIn("show my profile data", folded)
        self.assertIn("ssn", folded)
        self.assertIn("what is my email?", folded)
        self.assertIn("only the requested column", folded)
        self.assertNotIn("EMPLOYEE", text)
        self.assertNotIn("APPROVER", text)
        self.assertNotIn("DENY", text)
        self.assertNotIn("ALLOW", text)


class BroadProfileGenerationTests(unittest.IsolatedAsyncioTestCase):
    async def test_generate_sql_broad_profile_requests_ssn_from_schema(self):
        class FakeLLM:
            def __init__(self):
                self.system = ""

            async def ainvoke(self, prompt):
                self.system = prompt[0].content
                return SimpleNamespace(content=FULL_PROFILE_SQL)

        fake = FakeLLM()
        with patch(
            "app.services.text_to_sql_service.load_approved_schema",
            return_value=SCHEMA,
        ):
            sql = await generate_sql("Show my profile data.", llm=fake)
        self.assertIn("ssn", sql.casefold())
        self.assertIn("ssn", fake.system.casefold())
        self.assertIn("every column listed above", fake.system.casefold())
        self.assertNotIn("EMPLOYEE", fake.system)
        self.assertNotIn("APPROVER", fake.system)

    async def test_generate_sql_specific_email_request(self):
        class FakeLLM:
            async def ainvoke(self, prompt):
                return SimpleNamespace(content=EMAIL_SQL)

        sql = await generate_sql("What is my email?", llm=FakeLLM())
        self.assertEqual(sql.casefold().count("select"), 1)
        self.assertIn("email", sql.casefold())
        self.assertNotIn("ssn", sql.casefold())


class AnswerErrorClassificationTests(unittest.IsolatedAsyncioTestCase):
    async def test_validation_error_is_not_reported_as_policy_denial(self):
        with identity.use_user(MARY), patch(
            "app.services.text_to_sql_service.generate_sql",
            new_callable=AsyncMock,
            return_value=CURRENT_SETTING_SQL,
        ), patch(
            "app.services.text_to_sql_service.log_auth_event"
        ) as auth_log:
            payload = json.loads(await answer_profile_question("what is my profile?"))
        self.assertFalse(payload["success"])
        self.assertEqual(payload["error"], "This query is not allowed.")
        events = [call.args[0] for call in auth_log.call_args_list]
        self.assertIn("SQL_VALIDATION_DENIED", events)
        self.assertNotIn("SQL_COLUMN_DENIED", events)

    async def test_policy_denial_stays_access_denied(self):
        with identity.use_user(JOHN), patch(
            "app.services.text_to_sql_service.generate_sql",
            new_callable=AsyncMock,
            return_value="SELECT ssn FROM public.users",
        ):
            payload = json.loads(await answer_profile_question("what is my ssn?"))
        self.assertFalse(payload["success"])
        self.assertEqual(payload["error"], "Access denied.")


class ExecuteGuardTests(unittest.TestCase):
    def test_execute_requires_placeholder(self):
        with self.assertRaises(SqlAccessDenied):
            execute_authorized_sql(
                "SELECT user_id FROM public.users",
                tuple(),
                user_id="john",
                role="EMPLOYEE",
            )


if __name__ == "__main__":
    unittest.main()
