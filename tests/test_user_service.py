import asyncio
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.agent_api import chat
from app.api.ui_api import users
from app.services.user_service import (
    UserInactive,
    UserNotFound,
    get_active_user,
    list_active_users,
)
from app.services.service import ask_agent
from app import identity


class _FakeCursor:
    def __init__(self, rows, columns):
        self._rows = rows
        self.description = [SimpleNamespace(name=column) for column in columns]

    def execute(self, _sql, _params=None):
        return None

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor


def _connection_patch(rows, columns):
    cursor = _FakeCursor(rows, columns)

    @contextmanager
    def fake_connection():
        yield _FakeConnection(cursor)

    return fake_connection


class UserServiceTests(unittest.TestCase):
    def test_list_active_users_returns_id_name_role(self):
        rows = [
            ("john", "John", "EMPLOYEE"),
            ("mary", "Mary", "APPROVER"),
        ]
        with patch(
            "app.services.user_service.get_connection",
            _connection_patch(rows, ["user_id", "full_name", "role"]),
        ):
            result = list_active_users()

        self.assertEqual(
            result,
            [
                {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"},
                {"user_id": "mary", "full_name": "Mary", "role": "APPROVER"},
            ],
        )

    def test_get_active_user_loads_role_from_database(self):
        rows = [("mary", "Mary", "APPROVER", True)]
        with patch(
            "app.services.user_service.get_connection",
            _connection_patch(
                rows, ["user_id", "full_name", "role", "is_active"]
            ),
        ):
            user = get_active_user("mary")

        self.assertEqual(user["user_id"], "mary")
        self.assertEqual(user["role"], "APPROVER")

    def test_get_active_user_rejects_unknown_id(self):
        with patch(
            "app.services.user_service.get_connection",
            _connection_patch([], ["user_id", "full_name", "role", "is_active"]),
        ):
            with self.assertRaises(UserNotFound):
                get_active_user("nobody")

    def test_get_active_user_rejects_inactive(self):
        rows = [("john", "John", "EMPLOYEE", False)]
        with patch(
            "app.services.user_service.get_connection",
            _connection_patch(
                rows, ["user_id", "full_name", "role", "is_active"]
            ),
        ):
            with self.assertRaises(UserInactive):
                get_active_user("john")


class ChatUserApiTests(unittest.TestCase):
    @patch("app.api.ui_api.list_active_users")
    def test_users_endpoint(self, mock_list):
        mock_list.return_value = [
            {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"},
            {"user_id": "mary", "full_name": "Mary", "role": "APPROVER"},
        ]
        result = users()
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1]["user_id"], "mary")

    @patch("app.api.agent_api.ask_agent", new=MagicMock())
    @patch("app.api.agent_api.get_active_user")
    def test_chat_rejects_invalid_user(self, mock_get_user):
        from fastapi import HTTPException

        from app.api.agent_api import ChatRequest

        mock_get_user.side_effect = UserNotFound("nobody")
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(
                chat(
                    ChatRequest(
                        question="hi",
                        thread_id="t-1",
                        user_id="nobody",
                    )
                )
            )
        self.assertEqual(raised.exception.status_code, 403)

    @patch("app.api.agent_api.ask_agent")
    @patch("app.api.agent_api.get_active_user")
    def test_chat_uses_postgres_role_not_client_role(self, mock_get_user, mock_ask):
        import asyncio

        from app.api.agent_api import ChatRequest

        mock_get_user.return_value = {
            "user_id": "mary",
            "full_name": "Mary",
            "role": "APPROVER",
        }
        mock_ask.return_value = "ok"
        result = asyncio.run(
            chat(
                ChatRequest(
                    question="hi",
                    thread_id="t-1",
                    user_id="mary",
                )
            )
        )
        self.assertEqual(result["user_id"], "mary")
        self.assertEqual(result["role"], "APPROVER")
        self.assertEqual(result["answer"], "ok")
        self.assertFalse(result["cache_hit"])
        mock_ask.assert_called_once()
        self.assertEqual(mock_ask.call_args.args[2]["role"], "APPROVER")

    @patch("app.api.agent_api.ask_agent")
    @patch("app.api.agent_api.get_active_user")
    def test_chat_includes_cache_hit_flag(self, mock_get_user, mock_ask):
        import asyncio

        from app.api.agent_api import ChatRequest

        mock_get_user.return_value = {
            "user_id": "john",
            "full_name": "John",
            "role": "EMPLOYEE",
        }
        mock_ask.return_value = {
            "answer": "Your six-month premium is $1,204.00.",
            "cache_hit": True,
        }
        result = asyncio.run(
            chat(
                ChatRequest(
                    question="What is my insurance premium?",
                    thread_id="t-1",
                    user_id="john",
                )
            )
        )
        self.assertEqual(result["answer"], "Your six-month premium is $1,204.00.")
        self.assertTrue(result["cache_hit"])


class AskAgentIdentityTests(unittest.TestCase):
    @patch("app.services.service.supervisor_agent.ask")
    @patch("app.services.service._save_conversation_metadata")
    def test_ask_agent_exposes_postgres_user_to_workflow(self, _save, mock_ask):
        captured = {}

        async def fake_ask(question, thread_id):
            captured.update(identity.get_current_user())
            return "ok"

        mock_ask.side_effect = fake_ask
        asyncio.run(
            ask_agent(
                "hi",
                "t-1",
                {"user_id": "mary", "full_name": "Mary", "role": "APPROVER"},
            )
        )
        self.assertEqual(captured["user_id"], "mary")
        self.assertEqual(captured["role"], "APPROVER")
        self.assertIsNone(identity.current_user.get())

    @patch(
        "app.services.service.supervisor_agent.ask",
        side_effect=RuntimeError("agent failed"),
    )
    @patch("app.services.service._save_conversation_metadata")
    def test_ask_agent_resets_identity_on_error(self, _save, _ask):
        with self.assertRaises(RuntimeError):
            asyncio.run(
                ask_agent(
                    "hi",
                    "t-1",
                    {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"},
                )
            )
        self.assertIsNone(identity.current_user.get())

    @patch("app.services.service.conversations_table")
    def test_save_conversation_metadata_uses_request_user_id(self, mock_table):
        from app.services.service import _save_conversation_metadata

        with identity.use_user(
            {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
        ):
            _save_conversation_metadata("Need a laptop", "thread-john")

        key = mock_table.update_item.call_args.kwargs["Key"]
        values = mock_table.update_item.call_args.kwargs["ExpressionAttributeValues"]
        self.assertEqual(key["PK"], "USER#john")
        self.assertEqual(key["SK"], "CONV#thread-john")
        self.assertEqual(values[":user_id"], "john")
        self.assertIsNone(identity.current_user.get())


if __name__ == "__main__":
    unittest.main()
