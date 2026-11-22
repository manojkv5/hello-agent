import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from botocore.exceptions import ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import identity
from app.services.service import (
    ConversationDeleteError,
    ConversationNotFound,
    USER_ID,
    delete_conversation,
)

JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}


def _client_error(code: str = "InternalServerError") -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": "boom"}},
        "DeleteItem",
    )


class DeleteConversationTests(unittest.TestCase):
    @patch(
        "app.services.ui.conversation_deletion_service.is_protected_thread",
        return_value=False,
    )
    @patch("app.services.service.chat_agent.delete_thread")
    @patch("app.services.service.conversations_table")
    def test_delete_conversation_removes_registry_and_checkpoints(
        self, mock_table, mock_delete_thread, _protected
    ):
        mock_table.get_item.return_value = {"Item": {"thread_id": "t-1"}}

        with identity.use_user(JOHN):
            delete_conversation("t-1")

        mock_table.get_item.assert_called_once_with(
            Key={"PK": "USER#john", "SK": "CONV#t-1"}
        )
        mock_delete_thread.assert_called_once_with("t-1")
        mock_table.delete_item.assert_called_once_with(
            Key={"PK": "USER#john", "SK": "CONV#t-1"}
        )

    @patch("app.services.service.chat_agent.delete_thread")
    @patch("app.services.service.conversations_table")
    def test_delete_conversation_missing_is_not_found(
        self, mock_table, mock_delete_thread
    ):
        mock_table.get_item.return_value = {}

        with self.assertRaises(ConversationNotFound):
            with identity.use_user(JOHN):
                delete_conversation("missing")

        mock_delete_thread.assert_not_called()
        mock_table.delete_item.assert_not_called()

    @patch(
        "app.services.ui.conversation_deletion_service.is_protected_thread",
        return_value=False,
    )
    @patch("app.services.service.chat_agent.delete_thread")
    @patch("app.services.service.conversations_table")
    def test_delete_conversation_checkpoint_failure(
        self, mock_table, mock_delete_thread, _protected
    ):
        mock_table.get_item.return_value = {"Item": {"thread_id": "t-1"}}
        mock_delete_thread.side_effect = _client_error()

        with self.assertRaises(ConversationDeleteError):
            with identity.use_user(JOHN):
                delete_conversation("t-1")

        mock_table.delete_item.assert_not_called()


class DeleteConversationApiTests(unittest.TestCase):
    @patch("app.api.ui_api._require_user", return_value=JOHN)
    @patch("app.api.ui_api.delete_conversation")
    def test_delete_endpoint_404(self, mock_delete, _user):
        from fastapi import HTTPException

        from app.api.ui_api import remove_conversation

        mock_delete.side_effect = ConversationNotFound("missing")
        with self.assertRaises(HTTPException) as raised:
            remove_conversation("missing", user_id="john")
        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(raised.exception.detail, "Conversation not found")

    @patch("app.api.ui_api._require_user", return_value=JOHN)
    @patch("app.api.ui_api.delete_conversation")
    def test_delete_endpoint_success(self, mock_delete, _user):
        from app.api.ui_api import remove_conversation

        result = remove_conversation("t-1", user_id="john")
        self.assertEqual(result, {"thread_id": "t-1", "deleted": True})
        mock_delete.assert_called_once_with("t-1")

    @patch("app.api.ui_api._require_user", return_value=JOHN)
    @patch("app.api.ui_api.delete_all_conversations")
    def test_delete_all_endpoint_success(self, mock_delete_all, _user):
        from app.api.ui_api import remove_all_conversations

        mock_delete_all.return_value = {
            "deleted_count": 3,
            "protected_count": 0,
            "protected_reason": "Pending human approval",
            "deleted_thread_ids": ["a", "b", "c"],
            "protected_thread_ids": [],
        }
        result = remove_all_conversations(user_id="john")
        self.assertEqual(result["deleted_count"], 3)
        self.assertEqual(result["protected_count"], 0)


if __name__ == "__main__":
    unittest.main()
