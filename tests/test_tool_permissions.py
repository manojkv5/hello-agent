import asyncio
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.tools import tool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import identity
from app.agents import chat_agent
from app.security.conversation_access import ThreadAccessDenied
from app.security.tool_permissions import (
    UnauthorizedToolError,
    enforce_tool_calls,
    filter_tools,
    guard_tool,
    is_tool_allowed,
    permitted_tool_names,
    register_initialized_tools,
    reset_request_profile,
    resolve_permission_profile,
    use_request_profile,
)
from app.tools.math_tools import add, multiply

JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
JANE = {"user_id": "jane", "full_name": "Jane", "role": "EMPLOYEE"}
MARY = {"user_id": "mary", "full_name": "Mary", "role": "APPROVER"}
UNKNOWN = {"user_id": "stranger", "full_name": "Stranger", "role": "EMPLOYEE"}
INACTIVE = {"user_id": "inactive", "full_name": "Inactive", "role": "APPROVER"}
NO_ROLE = {"user_id": "norole", "full_name": "No Role", "role": "GHOST"}


def _default_store():
    return {
        "users": {
            "john": {"user_id": "john", "role": "EMPLOYEE", "is_active": True},
            "jane": {"user_id": "jane", "role": "EMPLOYEE", "is_active": True},
            "mary": {"user_id": "mary", "role": "APPROVER", "is_active": True},
            "inactive": {
                "user_id": "inactive",
                "role": "APPROVER",
                "is_active": False,
            },
            "norole": {"user_id": "norole", "role": "GHOST", "is_active": True},
        },
        "permissions": {
            "EMPLOYEE": [
                ("add", "LOCAL"),
                ("multiply", "LOCAL"),
            ],
            "APPROVER": [
                ("add", "LOCAL"),
                ("multiply", "LOCAL"),
                ("subtract", "MCP"),
                ("divide", "MCP"),
            ],
        },
    }


class _Col:
    def __init__(self, name):
        self.name = name


class FakeCursor:
    def __init__(self, store):
        self.store = store
        self._rows = []
        self.description = []

    def execute(self, sql, params=None):
        text = " ".join(str(sql).split()).lower()
        if "from users" in text:
            user = self.store["users"].get(params[0])
            self.description = [_Col("user_id"), _Col("role"), _Col("is_active")]
            self._rows = (
                [(user["user_id"], user["role"], user["is_active"])] if user else []
            )
        elif "from role_tool_permissions" in text:
            role = params[0]
            rows = self.store["permissions"].get(role, [])
            self.description = [_Col("tool_name"), _Col("source")]
            self._rows = list(rows)
        else:
            raise AssertionError(f"Unexpected SQL: {sql}")

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeConnection:
    def __init__(self, store):
        self.store = store

    def cursor(self):
        return FakeCursor(self.store)

    def close(self):
        return None


@contextmanager
def fake_connection(store):
    yield FakeConnection(store)


def _named(name: str):
    return SimpleNamespace(name=name)


def patch_permissions(store=None):
    data = store if store is not None else _default_store()
    register_initialized_tools(
        [add, multiply],
        [_named("subtract"), _named("divide")],
    )
    return patch(
        "app.security.tool_permissions.get_connection",
        lambda: fake_connection(data),
    )


class PermissionPolicyTests(unittest.TestCase):
    def test_john_local_only(self):
        with patch_permissions():
            self.assertEqual(permitted_tool_names("john"), frozenset({"add", "multiply"}))
            self.assertTrue(is_tool_allowed("add", "john"))
            self.assertTrue(is_tool_allowed("multiply", "john"))
            self.assertFalse(is_tool_allowed("subtract", "john"))
            self.assertFalse(is_tool_allowed("divide", "john"))

    def test_mary_all_four(self):
        with patch_permissions():
            self.assertEqual(
                permitted_tool_names("mary"),
                frozenset({"add", "multiply", "subtract", "divide"}),
            )

    def test_unknown_user_denied(self):
        with patch_permissions():
            self.assertEqual(permitted_tool_names("nobody"), frozenset())
            self.assertEqual(permitted_tool_names(""), frozenset())
            with identity.use_user(UNKNOWN):
                self.assertEqual(permitted_tool_names(), frozenset())
                with self.assertRaises(UnauthorizedToolError):
                    enforce_tool_calls(
                        [{"name": "add"}], resolve_permission_profile()
                    )

    def test_inactive_user_denied(self):
        with patch_permissions():
            self.assertEqual(permitted_tool_names("inactive"), frozenset())
            with identity.use_user(INACTIVE):
                with self.assertRaises(UnauthorizedToolError):
                    enforce_tool_calls(
                        [{"name": "add"}], resolve_permission_profile()
                    )

    def test_unknown_role_denied(self):
        with patch_permissions():
            self.assertEqual(permitted_tool_names("norole"), frozenset())

    def test_missing_permission_row_denied(self):
        store = _default_store()
        store["permissions"]["EMPLOYEE"] = [("add", "LOCAL")]
        with patch_permissions(store):
            self.assertTrue(is_tool_allowed("add", "john"))
            self.assertFalse(is_tool_allowed("multiply", "john"))

    def test_source_mismatch_denied(self):
        store = _default_store()
        store["permissions"]["APPROVER"] = [
            ("add", "LOCAL"),
            ("subtract", "LOCAL"),
        ]
        with patch_permissions(store), self.assertLogs(
            "app.security.auth", level="WARNING"
        ) as captured:
            self.assertTrue(is_tool_allowed("add", "mary"))
            self.assertFalse(is_tool_allowed("subtract", "mary"))
        output = "\n".join(captured.output)
        self.assertIn("issue=source_mismatch", output)
        self.assertIn("tool=subtract", output)
        self.assertNotIn("SELECT", output)

    def test_postgres_failure_denies_all(self):
        @contextmanager
        def boom():
            raise RuntimeError("connection refused")
            yield None

        with patch("app.security.tool_permissions.get_connection", boom):
            self.assertEqual(permitted_tool_names("john"), frozenset())
            self.assertFalse(is_tool_allowed("add", "john"))
            with identity.use_user(JOHN):
                with self.assertRaises(UnauthorizedToolError):
                    enforce_tool_calls(
                        [{"name": "add"}], resolve_permission_profile()
                    )

    def test_role_change_takes_effect_on_next_request(self):
        store = _default_store()
        with patch_permissions(store):
            self.assertIn("subtract", permitted_tool_names("mary"))
            store["users"]["mary"]["role"] = "EMPLOYEE"
            self.assertEqual(
                permitted_tool_names("mary"), frozenset({"add", "multiply"})
            )
            self.assertFalse(is_tool_allowed("subtract", "mary"))

    def test_duplicate_tool_rows_are_denied(self):
        store = _default_store()
        store["permissions"]["APPROVER"] = [
            ("add", "LOCAL"),
            ("subtract", "MCP"),
            ("subtract", "LOCAL"),
        ]
        with patch_permissions(store), self.assertLogs(
            "app.security.auth", level="WARNING"
        ) as captured:
            names = permitted_tool_names("mary")
            self.assertIn("add", names)
            self.assertNotIn("subtract", names)
        self.assertIn("issue=duplicate_permission_row", "\n".join(captured.output))

    def test_unknown_tool_registration_is_denied(self):
        with patch_permissions():
            register_initialized_tools([add, multiply], [])
            self.assertTrue(is_tool_allowed("add", "mary"))
            self.assertFalse(is_tool_allowed("subtract", "mary"))
            self.assertFalse(is_tool_allowed("divide", "mary"))

    def test_duplicate_tool_registration_is_denied(self):
        with patch_permissions():
            register_initialized_tools(
                [add, add, multiply],
                [_named("subtract"), _named("divide")],
            )
            self.assertFalse(is_tool_allowed("add", "john"))
            self.assertTrue(is_tool_allowed("multiply", "john"))


class FilterAndEnforceTests(unittest.TestCase):
    def test_filter_tools_for_john(self):
        @tool
        def subtract(a: float, b: float) -> float:
            """Subtract a - b."""
            return a - b

        @tool
        def divide(a: float, b: float) -> float:
            """Divide a / b."""
            return a / b

        with patch_permissions():
            filtered = filter_tools([add, multiply, subtract, divide], "john")
        self.assertEqual({item.name for item in filtered}, {"add", "multiply"})

    def test_fabricated_unauthorized_tool_call_rejected(self):
        with patch_permissions():
            with identity.use_user(JOHN):
                with self.assertRaises(UnauthorizedToolError):
                    enforce_tool_calls(
                        [{"name": "subtract", "args": {"a": 5, "b": 2}, "id": "x"}],
                        resolve_permission_profile(),
                    )


class GuardedExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_john_can_run_add_and_multiply(self):
        with patch_permissions():
            profile = resolve_permission_profile("john")
            guarded_add = guard_tool(add, profile)
            guarded_mul = guard_tool(multiply, profile)
            self.assertEqual(await guarded_add.ainvoke({"a": 2, "b": 3}), 5)
            self.assertEqual(await guarded_mul.ainvoke({"a": 2, "b": 3}), 6)

    async def test_john_cannot_run_mcp_tools_and_they_are_not_invoked(self):
        invoked = []

        @tool
        def subtract(a: float, b: float) -> float:
            """Subtract a - b."""
            invoked.append("subtract")
            return a - b

        @tool
        def divide(a: float, b: float) -> float:
            """Divide a / b."""
            invoked.append("divide")
            return a / b

        with patch_permissions():
            profile = resolve_permission_profile("john")
            guarded_sub = guard_tool(subtract, profile)
            guarded_div = guard_tool(divide, profile)
            with self.assertRaises(UnauthorizedToolError):
                await guarded_sub.ainvoke({"a": 5, "b": 2})
            with self.assertRaises(UnauthorizedToolError):
                await guarded_div.ainvoke({"a": 8, "b": 2})
        self.assertEqual(invoked, [])

    async def test_mary_can_run_all_four(self):
        invoked = []

        @tool
        def subtract(a: float, b: float) -> float:
            """Subtract a - b."""
            invoked.append("subtract")
            return a - b

        @tool
        def divide(a: float, b: float) -> float:
            """Divide a / b."""
            invoked.append("divide")
            return a / b

        with patch_permissions():
            profile = resolve_permission_profile("mary")
            self.assertEqual(await guard_tool(add, profile).ainvoke({"a": 1, "b": 1}), 2)
            self.assertEqual(
                await guard_tool(multiply, profile).ainvoke({"a": 2, "b": 4}), 8
            )
            self.assertEqual(
                await guard_tool(subtract, profile).ainvoke({"a": 5, "b": 2}), 3
            )
            self.assertEqual(
                await guard_tool(divide, profile).ainvoke({"a": 8, "b": 2}), 4
            )
        self.assertEqual(invoked, ["subtract", "divide"])


class GraphIsolationTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        chat_agent._graphs = {}
        chat_agent._graph = None
        chat_agent._tool_catalog = []

    def test_separate_compiled_graphs_per_profile(self):
        @tool
        def subtract(a: float, b: float) -> float:
            """Subtract a - b."""
            return a - b

        @tool
        def divide(a: float, b: float) -> float:
            """Divide a / b."""
            return a / b

        def fake_build(tools, profile):
            names = tuple(sorted(getattr(item, "name", "") for item in tools))
            return SimpleNamespace(
                tool_names=names,
                prompt_tools=names,
            )

        with patch_permissions(), patch.object(
            chat_agent, "_build_graph", side_effect=fake_build
        ):
            chat_agent.register_tool_catalog(
                [add, multiply], [subtract, divide]
            )
            with identity.use_user(JOHN):
                john_graph = chat_agent._require_graph()
            with identity.use_user(MARY):
                mary_graph = chat_agent._require_graph()
            with identity.use_user(UNKNOWN):
                unknown_graph = chat_agent._require_graph()

        self.assertIsNot(john_graph, mary_graph)
        self.assertEqual(john_graph.tool_names, ("add", "multiply"))
        self.assertEqual(
            mary_graph.tool_names, ("add", "divide", "multiply", "subtract")
        )
        self.assertEqual(unknown_graph.tool_names, ())
        self.assertEqual(john_graph.prompt_tools, john_graph.tool_names)
        self.assertEqual(mary_graph.prompt_tools, mary_graph.tool_names)

    async def test_concurrent_john_and_mary_do_not_share_permissions(self):
        def fake_build(tools, profile):
            names = tuple(sorted(getattr(item, "name", "") for item in tools))
            return SimpleNamespace(
                tool_names=names,
                prompt_tools=names,
            )

        with patch_permissions(), patch.object(
            chat_agent, "_build_graph", side_effect=fake_build
        ):
            chat_agent.register_tool_catalog(
                [add, multiply], [_named("subtract"), _named("divide")]
            )

            async def john_side():
                with identity.use_user(JOHN):
                    await asyncio.sleep(0.02)
                    return (
                        permitted_tool_names(),
                        chat_agent._require_graph().tool_names,
                        chat_agent._require_graph().prompt_tools,
                        is_tool_allowed("subtract"),
                    )

            async def mary_side():
                with identity.use_user(MARY):
                    await asyncio.sleep(0.01)
                    return (
                        permitted_tool_names(),
                        chat_agent._require_graph().tool_names,
                        chat_agent._require_graph().prompt_tools,
                        is_tool_allowed("subtract"),
                    )

            john_result, mary_result = await asyncio.gather(john_side(), mary_side())

        self.assertEqual(john_result[0], frozenset({"add", "multiply"}))
        self.assertEqual(john_result[1], ("add", "multiply"))
        self.assertEqual(john_result[2], ("add", "multiply"))
        self.assertFalse(john_result[3])
        self.assertEqual(
            mary_result[0], frozenset({"add", "multiply", "subtract", "divide"})
        )
        self.assertTrue(mary_result[3])


class SharedGraphAttributionTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        chat_agent._graphs = {}
        chat_agent._graph = None
        chat_agent._tool_catalog = []

    async def test_identical_permissions_log_requesting_user(self):
        with patch_permissions():
            john_profile = resolve_permission_profile("john")
            jane_profile = resolve_permission_profile("jane")
            self.assertEqual(john_profile.cache_key(), jane_profile.cache_key())
            guarded = guard_tool(add, john_profile)
            token = use_request_profile(jane_profile)
            try:
                with self.assertLogs("app.security.auth", level="INFO") as captured:
                    result = await guarded.ainvoke({"a": 2, "b": 3})
            finally:
                reset_request_profile(token)
        self.assertEqual(result, 5)
        execution = [
            line for line in captured.output if "event=TOOL_EXECUTION" in line
        ]
        self.assertTrue(execution)
        self.assertIn("user_id=jane", execution[0])
        self.assertNotIn("user_id=john", execution[0])

    async def test_concurrent_identical_permissions_do_not_leak_identity(self):
        with patch_permissions():
            john_profile = resolve_permission_profile("john")
            jane_profile = resolve_permission_profile("jane")
            guarded = guard_tool(add, john_profile)

            async def run_as(user, profile):
                with identity.use_user(user):
                    token = use_request_profile(profile)
                    try:
                        await asyncio.sleep(0.01)
                        return await guarded.ainvoke({"a": 1, "b": 1})
                    finally:
                        reset_request_profile(token)

            with self.assertLogs("app.security.auth", level="INFO") as captured:
                john_result, jane_result = await asyncio.gather(
                    run_as(JOHN, john_profile),
                    run_as(JANE, jane_profile),
                )
        self.assertEqual(john_result, 2)
        self.assertEqual(jane_result, 2)
        execution = [
            line for line in captured.output if "event=TOOL_EXECUTION" in line
        ]
        users = {line.split("user_id=")[1].split()[0] for line in execution}
        self.assertEqual(users, {"john", "jane"})
        self.assertTrue(all("user_id=john" not in line or "user_id=jane" not in line for line in execution))

    def test_shared_graph_cache_for_identical_permissions(self):
        def fake_build(tools, profile):
            return SimpleNamespace(tool_names=tuple(sorted(profile.names)))

        with patch_permissions(), patch.object(
            chat_agent, "_build_graph", side_effect=fake_build
        ):
            chat_agent.register_tool_catalog([add, multiply], [])
            with identity.use_user(JOHN):
                john_graph = chat_agent._require_graph()
            with identity.use_user(JANE):
                jane_graph = chat_agent._require_graph()
        self.assertIs(john_graph, jane_graph)


class ThreadOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_cannot_use_another_users_thread_id(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item", return_value=None
        ):
            with self.assertRaises(ThreadAccessDenied):
                chat_agent._thread_config("mary-thread")
            with self.assertRaises(ThreadAccessDenied):
                chat_agent.delete_thread("mary-thread")

        owned = {"thread_id": "john-thread", "user_id": "john"}
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item", return_value=owned
        ):
            config = chat_agent._thread_config("john-thread")
        self.assertEqual(config["configurable"]["thread_id"], "john-thread")


class AuthLoggingTests(unittest.IsolatedAsyncioTestCase):
    async def test_john_add_allowed_logs_tool_execution(self):
        with patch_permissions(), self.assertLogs(
            "app.security.auth", level="INFO"
        ) as captured:
            profile = resolve_permission_profile("john")
            result = await guard_tool(add, profile).ainvoke({"a": 2, "b": 3})
        self.assertEqual(result, 5)
        output = "\n".join(captured.output)
        self.assertIn("event=AUTH_USER", output)
        self.assertIn("user_id=john", output)
        self.assertIn("role=EMPLOYEE", output)
        self.assertIn("is_active=True", output)
        self.assertIn("event=AUTH_PERMISSIONS", output)
        self.assertIn("add:LOCAL", output)
        self.assertIn("decision=ALLOW_PROFILE", output)
        execution = [line for line in captured.output if "event=TOOL_EXECUTION" in line]
        self.assertTrue(execution)
        self.assertIn("INFO", execution[0])
        self.assertIn("tool_name=add", execution[0])
        self.assertIn("role=EMPLOYEE", execution[0])
        self.assertIn("source=LOCAL", execution[0])
        self.assertIn("decision=ALLOW", execution[0])
        self.assertIn("result=success", execution[0])
        self.assertIn("duration_ms=", execution[0])
        self.assertIn("correlation_id=", execution[0])
        self.assertNotIn("event=TOOL_AUTH_DENIED", output)
        self.assertNotRegex(output, r"\bargs=")
        self.assertNotIn("password", output.lower())

    async def test_john_subtract_denied_logs_warning(self):
        @tool
        def subtract(a: float, b: float) -> float:
            """Subtract a - b."""
            raise AssertionError("subtract must not run")

        with patch_permissions(), self.assertLogs(
            "app.security.auth", level="INFO"
        ) as captured:
            profile = resolve_permission_profile("john")
            with self.assertRaises(UnauthorizedToolError):
                await guard_tool(subtract, profile).ainvoke({"a": 5, "b": 2})
        denied = [line for line in captured.output if "event=TOOL_AUTH_DENIED" in line]
        self.assertTrue(denied)
        self.assertIn("WARNING", denied[0])
        self.assertIn("user_id=john", denied[0])
        self.assertIn("role=EMPLOYEE", denied[0])
        self.assertIn("tool_name=subtract", denied[0])
        self.assertIn("source=MCP", denied[0])
        self.assertIn("decision=DENY", denied[0])
        self.assertIn("reason=tool_not_permitted", denied[0])
        self.assertFalse(
            any("event=TOOL_EXECUTION" in line for line in captured.output)
        )

    def test_database_error_logs_fail_closed(self):
        @contextmanager
        def boom():
            raise RuntimeError("connection refused")
            yield None

        with patch("app.security.tool_permissions.get_connection", boom):
            with self.assertLogs("app.security.auth", level="ERROR") as captured:
                self.assertEqual(permitted_tool_names("john"), frozenset())
        output = "\n".join(captured.output)
        self.assertIn("event=AUTH_DATABASE_ERROR", output)
        self.assertIn("user_id=john", output)
        self.assertIn("error_category=permission_store_unavailable", output)
        self.assertIn("decision=FAIL_CLOSED", output)
        self.assertNotIn("connection refused", output)


if __name__ == "__main__":
    unittest.main()
