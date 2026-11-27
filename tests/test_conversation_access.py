import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import identity
from app.security.conversation_access import ThreadAccessDenied, require_owned_thread
from app.services.service import (
    ConversationNotFound,
    _registry_user_id,
    _save_conversation_metadata,
    _user_pk,
    get_conversation_messages,
)

JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
MARY = {"user_id": "mary", "full_name": "Mary", "role": "APPROVER"}
UNKNOWN = {"user_id": "stranger", "full_name": "Stranger", "role": "EMPLOYEE"}

JOHN_THREAD = "john-thread"
MARY_THREAD = "mary-thread"
DENIED = "Conversation access denied."


def _item(thread_id: str, user_id: str | None, **extra) -> dict:
    record = {"PK": f"USER#{user_id or 'missing'}", "SK": f"CONV#{thread_id}", "thread_id": thread_id}
    if user_id is not None:
        record["user_id"] = user_id
    record.update(extra)
    return record


class RequireOwnedThreadTests(unittest.TestCase):
    def test_john_owns_johns_conversation(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(JOHN_THREAD, "john"),
        ):
            require_owned_thread(JOHN_THREAD)

    def test_john_cannot_access_marys_conversation(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(MARY_THREAD, "mary"),
        ):
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread(MARY_THREAD)
        self.assertEqual(str(raised.exception), DENIED)

    def test_mary_owns_marys_conversation(self):
        with identity.use_user(MARY), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(MARY_THREAD, "mary"),
        ):
            require_owned_thread(MARY_THREAD)

    def test_mary_cannot_access_johns_conversation(self):
        with identity.use_user(MARY), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(JOHN_THREAD, "john"),
        ):
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread(JOHN_THREAD)
        self.assertEqual(str(raised.exception), DENIED)

    def test_missing_identity_user_id_is_denied(self):
        with identity.use_user(
            {"user_id": "", "full_name": "Blank", "role": "EMPLOYEE"}
        ), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(JOHN_THREAD, "john"),
        ):
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread(JOHN_THREAD)
        self.assertEqual(str(raised.exception), DENIED)

    def test_unknown_user_is_denied(self):
        with identity.use_user(UNKNOWN), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(JOHN_THREAD, "john"),
        ):
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread(JOHN_THREAD)
        self.assertEqual(str(raised.exception), DENIED)

    def test_missing_thread_is_denied(self):
        with identity.use_user(JOHN):
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread("")
            self.assertEqual(str(raised.exception), DENIED)
            with self.assertRaises(ThreadAccessDenied):
                require_owned_thread("   ")

    def test_missing_conversation_is_denied(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            return_value=None,
        ):
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread(JOHN_THREAD)
        self.assertEqual(str(raised.exception), DENIED)

    def test_missing_owner_field_is_denied(self):
        item = _item(JOHN_THREAD, None)
        item.pop("user_id", None)
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            return_value=item,
        ):
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread(JOHN_THREAD)
        self.assertEqual(str(raised.exception), DENIED)

    def test_unauthenticated_user_is_denied(self):
        with self.assertRaises(ThreadAccessDenied) as raised:
            require_owned_thread(JOHN_THREAD)
        self.assertEqual(str(raised.exception), DENIED)

    def test_dynamodb_failure_is_denied(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            side_effect=RuntimeError("ProvisionedThroughputExceeded"),
        ):
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread(JOHN_THREAD)
        self.assertEqual(str(raised.exception), DENIED)
        self.assertNotIn("ProvisionedThroughputExceeded", str(raised.exception))


class ThreadAccessLoggingTests(unittest.TestCase):
    def test_john_allowed_logs_check_and_allow(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(JOHN_THREAD, "john"),
        ), self.assertLogs("app.security.auth", level="INFO") as captured:
            require_owned_thread(JOHN_THREAD)
        output = "\n".join(captured.output)
        self.assertIn("event=THREAD_ACCESS_CHECK", output)
        self.assertIn("event=THREAD_ACCESS_ALLOWED", output)
        self.assertIn("requester_user_id=john", output)
        self.assertIn(f"thread_id={JOHN_THREAD}", output)
        self.assertIn("owner_user_id=john", output)
        self.assertIn("decision=ALLOW", output)
        self.assertIn("correlation_id=", output)
        self.assertNotIn("event=THREAD_ACCESS_DENIED", output)
        self.assertNotIn("password", output.lower())
        self.assertNotIn("token", output.lower())

    def test_john_denied_mary_logs_owner_mismatch(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(MARY_THREAD, "mary"),
        ), self.assertLogs("app.security.auth", level="INFO") as captured:
            with self.assertRaises(ThreadAccessDenied):
                require_owned_thread(MARY_THREAD)
        denied = [
            line for line in captured.output if "event=THREAD_ACCESS_DENIED" in line
        ]
        self.assertTrue(denied)
        self.assertIn("WARNING", denied[0])
        self.assertIn("requester_user_id=john", denied[0])
        self.assertIn("owner_user_id=mary", denied[0])
        self.assertIn(f"thread_id={MARY_THREAD}", denied[0])
        self.assertIn("decision=DENY", denied[0])
        self.assertIn("reason=owner_mismatch", denied[0])
        self.assertEqual(
            "\n".join(captured.output).count("event=THREAD_ACCESS_DENIED"), 1
        )

    def test_mary_allowed_logs_allow(self):
        with identity.use_user(MARY), patch(
            "app.services.service._get_conversation_item",
            return_value=_item(MARY_THREAD, "mary"),
        ), self.assertLogs("app.security.auth", level="INFO") as captured:
            require_owned_thread(MARY_THREAD)
        output = "\n".join(captured.output)
        self.assertIn("event=THREAD_ACCESS_ALLOWED", output)
        self.assertIn("requester_user_id=mary", output)
        self.assertIn("owner_user_id=mary", output)

    def test_missing_conversation_does_not_log_owner(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            return_value=None,
        ), self.assertLogs("app.security.auth", level="INFO") as captured:
            with self.assertRaises(ThreadAccessDenied):
                require_owned_thread(JOHN_THREAD)
        denied = [
            line for line in captured.output if "event=THREAD_ACCESS_DENIED" in line
        ]
        self.assertTrue(denied)
        self.assertIn("reason=conversation_not_found", denied[0])
        self.assertNotIn("owner_user_id=", denied[0])

    def test_lookup_failure_logs_error_without_db_details(self):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            side_effect=RuntimeError("ProvisionedThroughputExceeded"),
        ), self.assertLogs("app.security.auth", level="ERROR") as captured:
            with self.assertRaises(ThreadAccessDenied) as raised:
                require_owned_thread(JOHN_THREAD)
        output = "\n".join(captured.output)
        self.assertEqual(str(raised.exception), DENIED)
        self.assertIn("event=THREAD_LOOKUP_FAILED", output)
        self.assertIn("decision=FAIL_CLOSED", output)
        self.assertIn("reason=dynamodb_unavailable", output)
        self.assertNotIn("ProvisionedThroughputExceeded", output)
        self.assertNotIn("event=THREAD_ACCESS_DENIED", output)


class RegistryIdentityTests(unittest.TestCase):
    def test_registry_user_id_requires_identity(self):
        with self.assertRaises(ThreadAccessDenied) as raised:
            _registry_user_id()
        self.assertEqual(str(raised.exception), DENIED)

    def test_registry_user_id_rejects_blank_user_id(self):
        with identity.use_user({"user_id": "  ", "full_name": "Blank", "role": "EMPLOYEE"}):
            with self.assertRaises(ThreadAccessDenied) as raised:
                _registry_user_id()
        self.assertEqual(str(raised.exception), DENIED)

    def test_registry_user_id_does_not_use_local_user(self):
        from app.services.service import USER_ID

        with identity.use_user(JOHN):
            self.assertEqual(_registry_user_id(), "john")
            self.assertEqual(_user_pk(), "USER#john")
            self.assertNotEqual(_registry_user_id(), USER_ID)

    @patch("app.services.service.conversations_table")
    def test_save_metadata_fails_closed_without_identity(self, mock_table):
        with self.assertRaises(ThreadAccessDenied):
            _save_conversation_metadata("hello", JOHN_THREAD)
        mock_table.update_item.assert_not_called()

    @patch("app.services.service.conversations_table")
    def test_get_conversation_item_uses_current_user_partition(self, mock_table):
        mock_table.get_item.return_value = {"Item": _item(JOHN_THREAD, "john")}
        from app.services.service import _get_conversation_item

        with identity.use_user(JOHN):
            item = _get_conversation_item(JOHN_THREAD)
        mock_table.get_item.assert_called_once_with(
            Key={"PK": "USER#john", "SK": f"CONV#{JOHN_THREAD}"}
        )
        self.assertEqual(item["user_id"], "john")


class GetMessagesOwnershipTests(unittest.TestCase):
    @patch("app.services.service.list_visible_messages", return_value=[{"role": "user", "text": "hi"}])
    @patch(
        "app.services.service._get_conversation_item",
        return_value={"thread_id": "john-thread", "user_id": "john"},
    )
    def test_john_can_read_own_messages(self, _item, _transcript):
        with identity.use_user(JOHN):
            messages = get_conversation_messages(JOHN_THREAD)
        self.assertEqual(messages[0]["text"], "hi")

    @patch("app.services.service.list_visible_messages")
    @patch(
        "app.services.service._get_conversation_item",
        return_value={"thread_id": "mary-thread", "user_id": "mary"},
    )
    def test_john_cannot_read_marys_messages(self, _item, mock_transcript):
        with identity.use_user(JOHN):
            with self.assertRaises(ConversationNotFound):
                get_conversation_messages(MARY_THREAD)
        mock_transcript.assert_not_called()

    @patch("app.services.service.list_visible_messages", return_value=[{"role": "user", "text": "ok"}])
    @patch(
        "app.services.service._get_conversation_item",
        return_value={"thread_id": "mary-thread", "user_id": "mary"},
    )
    def test_mary_can_read_own_messages(self, _item, _transcript):
        with identity.use_user(MARY):
            messages = get_conversation_messages(MARY_THREAD)
        self.assertEqual(messages[0]["text"], "ok")

    @patch("app.services.service.chat_agent.get_messages")
    @patch("app.services.service.list_visible_messages")
    def test_missing_conversation_does_not_read_checkpoints(self, mock_transcript, mock_chat):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            return_value=None,
        ):
            with self.assertRaises(ConversationNotFound):
                get_conversation_messages(JOHN_THREAD)
        mock_transcript.assert_not_called()
        mock_chat.assert_not_called()

    @patch("app.services.service.list_visible_messages")
    def test_dynamodb_failure_does_not_read_messages(self, mock_transcript):
        with identity.use_user(JOHN), patch(
            "app.services.service._get_conversation_item",
            side_effect=RuntimeError("boom"),
        ):
            with self.assertRaises(ConversationNotFound):
                get_conversation_messages(JOHN_THREAD)
        mock_transcript.assert_not_called()


if __name__ == "__main__":
    unittest.main()

