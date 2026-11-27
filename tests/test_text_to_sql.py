import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import identity
from app.security.policy_engine import evaluate_policy
from app.security.sql_errors import (
    PolicyStoreUnavailable,
    SqlAccessDenied,
    SqlValidationError,
)
from app.security.sql_rewriter import rewrite_sql
from app.security.sql_validator import validate_select
from app.services.sql_execution_service import execute_authorized_sql
from app.services.text_to_sql_service import run_authorized_sql
from app.tools.sql_tool import query_user_profile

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
JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
MARY = {"user_id": "mary", "full_name": "Mary", "role": "APPROVER"}
PROFILE_SQL = "SELECT user_id, full_name, email, ssn FROM public.users"


def _db_configured() -> bool:
    return all(
        os.getenv(name, "").strip()
        for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    )


@contextmanager
def _as(user):
    with identity.use_user(user):
        yield user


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
            evaluate_policy("EMPLOYEE", "users.ssn", "read", policies=approver_only),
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
        tree = validate_select(PROFILE_SQL)
        self.assertEqual(tree.key, "select")


class SqlRewriterTests(unittest.TestCase):
    def test_employee_projection_drops_ssn(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            sql, params = rewrite_sql(PROFILE_SQL, role="EMPLOYEE", user_id="john")
        self.assertNotIn("ssn", sql.casefold())
        self.assertIn("full_name", sql.casefold())
        self.assertEqual(params, ("john",))
        self.assertIn("%s", sql)

    def test_approver_projection_keeps_ssn(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            sql, params = rewrite_sql(PROFILE_SQL, role="APPROVER", user_id="mary")
        self.assertIn("ssn", sql.casefold())
        self.assertEqual(params, ("mary",))

    def test_employee_star_excludes_ssn(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            sql, _params = rewrite_sql(
                "SELECT * FROM public.users", role="EMPLOYEE", user_id="john"
            )
        self.assertNotIn("ssn", sql.casefold())
        self.assertIn("email", sql.casefold())

    def test_approver_star_includes_ssn(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            sql, _params = rewrite_sql(
                "SELECT * FROM public.users", role="APPROVER", user_id="mary"
            )
        self.assertIn("ssn", sql.casefold())

    def test_employee_ssn_alias_and_expression_denied(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            with self.assertRaises(SqlAccessDenied):
                rewrite_sql(
                    "SELECT ssn AS email FROM public.users",
                    role="EMPLOYEE",
                    user_id="john",
                )
            with self.assertRaises(SqlAccessDenied):
                rewrite_sql(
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
                rewrite_sql(
                    "SELECT full_name FROM public.users WHERE ssn = '000-00-0001'",
                    role="EMPLOYEE",
                    user_id="john",
                )
            with self.assertRaises(SqlAccessDenied):
                rewrite_sql(
                    "SELECT full_name FROM public.users ORDER BY ssn",
                    role="EMPLOYEE",
                    user_id="john",
                )

    def test_llm_user_id_filter_is_replaced(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            return_value=POLICIES,
        ):
            sql, params = rewrite_sql(
                "SELECT user_id, full_name FROM public.users WHERE user_id = 'mary'",
                role="EMPLOYEE",
                user_id="john",
            )
        self.assertEqual(params, ("john",))
        self.assertNotIn("mary", sql.casefold())

    def test_policy_failure_is_denied(self):
        with patch(
            "app.security.sql_rewriter.load_active_policies",
            side_effect=PolicyStoreUnavailable("Access denied."),
        ):
            with self.assertRaises(SqlAccessDenied):
                rewrite_sql(PROFILE_SQL, role="APPROVER", user_id="mary")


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
