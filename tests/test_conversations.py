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
    get_conversation_messages,
)

JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}


def _client_error(code: str = "InternalServerError") -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": "boom"}},
        "DeleteItem",
    )


class ConversationHistoryTests(unittest.TestCase):
    @patch("app.services.service.chat_agent.get_messages")
    @patch("app.services.service.list_visible_messages")
    @patch(
        "app.services.service._get_conversation_item",
        return_value={"thread_id": "t-1", "user_id": "john"},
    )
    def test_prefers_shared_transcript(self, _item, mock_transcript, mock_chat):
        mock_transcript.return_value = [
            {"role": "user", "text": "coverage?"},
            {"role": "assistant", "text": "$500k"},
        ]
        with identity.use_user(JOHN):
            messages = get_conversation_messages("t-1")
        self.assertEqual(messages[0]["text"], "coverage?")
        mock_chat.assert_not_called()

    @patch("app.services.service.chat_agent.get_messages", return_value=[])
    @patch("app.services.service.list_visible_messages", return_value=[])
    @patch(
        "app.services.service._get_conversation_item",
        return_value={"thread_id": "t-1", "user_id": "john"},
    )
    def test_falls_back_to_chat_checkpoints(self, _item, _transcript, mock_chat):
        from langchain_core.messages import HumanMessage

        mock_chat.return_value = [HumanMessage(content="legacy")]
        with identity.use_user(JOHN):
            messages = get_conversation_messages("t-1")
        self.assertEqual(messages[0]["text"], "legacy")


class DeleteConversationTests(unittest.TestCase):
    @patch(
        "app.services.ui.conversation_deletion_service.is_protected_thread",
        return_value=False,
    )
    @patch(
        "app.services.ui.conversation_deletion_service.conversation_transcript.delete_transcript"
    )
    @patch("app.services.service.purchase_order_agent.delete_thread")
    @patch("app.services.service.rag_agent.delete_thread")
    @patch("app.services.service.chat_agent.delete_thread")
    @patch("app.services.service.conversations_table")
    def test_delete_conversation_removes_registry_and_checkpoints(
        self, mock_table, mock_delete_thread, mock_rag_delete, mock_po_delete, mock_transcript, _protected
    ):
        mock_table.get_item.return_value = {
            "Item": {"thread_id": "t-1", "user_id": "john"}
        }

        with identity.use_user(JOHN):
            delete_conversation("t-1")

        mock_table.get_item.assert_called_once_with(
            Key={"PK": "USER#john", "SK": "CONV#t-1"}
        )
        mock_delete_thread.assert_called_once_with("t-1")
        mock_rag_delete.assert_called_once_with("t-1")
        mock_po_delete.assert_called_once_with("t-1")
        mock_transcript.assert_called_once_with("t-1")
        mock_table.delete_item.assert_called_once_with(
            Key={"PK": "USER#john", "SK": "CONV#t-1"}
        )

    @patch(
        "app.services.ui.conversation_deletion_service.conversation_transcript.delete_transcript"
    )
    @patch("app.services.service.purchase_order_agent.delete_thread")
    @patch("app.services.service.rag_agent.delete_thread")
    @patch("app.services.service.chat_agent.delete_thread")
    @patch("app.services.service.conversations_table")
    def test_delete_conversation_missing_is_not_found(
        self, mock_table, mock_delete_thread, mock_rag_delete, mock_po_delete, mock_transcript
    ):
        mock_table.get_item.return_value = {}

        with self.assertRaises(ConversationNotFound):
            with identity.use_user(JOHN):
                delete_conversation("missing")

        mock_delete_thread.assert_not_called()
        mock_rag_delete.assert_not_called()
        mock_po_delete.assert_not_called()
        mock_transcript.assert_not_called()
        mock_table.delete_item.assert_not_called()

    @patch(
        "app.services.ui.conversation_deletion_service.is_protected_thread",
        return_value=False,
    )
    @patch(
        "app.services.ui.conversation_deletion_service.conversation_transcript.delete_transcript"
    )
    @patch("app.services.service.purchase_order_agent.delete_thread")
    @patch("app.services.service.rag_agent.delete_thread")
    @patch("app.services.service.chat_agent.delete_thread")
    @patch("app.services.service.conversations_table")
    def test_delete_conversation_checkpoint_failure(
        self, mock_table, mock_delete_thread, mock_rag_delete, mock_po_delete, mock_transcript, _protected
    ):
        mock_table.get_item.return_value = {
            "Item": {"thread_id": "t-1", "user_id": "john"}
        }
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
