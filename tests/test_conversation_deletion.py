import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from botocore.exceptions import ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.security.conversation_access import ThreadAccessDenied
from app.services.service import ConversationDeleteError, ConversationNotFound, USER_ID
from app.services.ui.conversation_deletion_service import (
    PROTECTED_REASON,
    ApprovalStatusUnverified,
    ConversationProtected,
    delete_all_chat_history,
    delete_owned_conversation,
    is_protected_thread,
)


def _client_error() -> ClientError:
    return ClientError(
        {"Error": {"Code": "InternalServerError", "Message": "boom"}},
        "DeleteItem",
    )


def _conversations(*thread_ids):
    return [
        {"thread_id": thread_id, "title": thread_id, "last_activity": str(index)}
        for index, thread_id in enumerate(thread_ids)
    ]


class SafeChatHistoryDeletionTests(unittest.TestCase):
    def setUp(self):
        patcher = patch(
            "app.services.ui.conversation_deletion_service.conversation_transcript.delete_transcript"
        )
        self.mock_delete_transcript = patcher.start()
        self.addCleanup(patcher.stop)
        own = patch(
            "app.services.ui.conversation_deletion_service.require_owned_thread"
        )
        own.start()
        self.addCleanup(own.stop)

    @patch("app.services.ui.conversation_deletion_service.is_protected_thread", return_value=False)
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_completed_chat_thread_is_deleted(self, mock_registry, _protected):
        mock_registry._get_conversation_item.return_value = {"thread_id": "chat-done"}
        mock_registry._user_pk.return_value = f"USER#{USER_ID}"
        mock_registry._conversation_sk.side_effect = lambda thread_id: f"CONV#{thread_id}"

        delete_owned_conversation("chat-done")

        mock_registry.chat_agent.delete_thread.assert_called_once_with("chat-done")
        mock_registry.rag_agent.delete_thread.assert_called_once_with("chat-done")
        mock_registry.purchase_order_agent.delete_thread.assert_called_once_with("chat-done")
        self.mock_delete_transcript.assert_called_once_with("chat-done")
        mock_registry.conversations_table.delete_item.assert_called_once_with(
            Key={"PK": f"USER#{USER_ID}", "SK": "CONV#chat-done"}
        )

    @patch("app.services.ui.conversation_deletion_service.get_approval_status", return_value=None)
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_chat_without_pending_approval_is_deleted(self, mock_registry, _status):
        mock_registry._get_conversation_item.return_value = {"thread_id": "plain-chat"}
        mock_registry._user_pk.return_value = f"USER#{USER_ID}"
        mock_registry._conversation_sk.side_effect = lambda thread_id: f"CONV#{thread_id}"

        delete_owned_conversation("plain-chat")

        mock_registry.chat_agent.delete_thread.assert_called_once_with("plain-chat")
        mock_registry.rag_agent.delete_thread.assert_called_once_with("plain-chat")
        mock_registry.purchase_order_agent.delete_thread.assert_called_once_with("plain-chat")
        self.mock_delete_transcript.assert_called_once_with("plain-chat")

    @patch(
        "app.services.ui.conversation_deletion_service.get_approval_status",
        return_value="PENDING",
    )
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_pending_approval_thread_is_preserved(self, mock_registry, _status):
        mock_registry._get_conversation_item.return_value = {"thread_id": "pending-thread"}

        with self.assertRaises(ConversationProtected):
            delete_owned_conversation("pending-thread")

        mock_registry.chat_agent.delete_thread.assert_not_called()
        mock_registry.rag_agent.delete_thread.assert_not_called()
        mock_registry.purchase_order_agent.delete_thread.assert_not_called()
        self.mock_delete_transcript.assert_not_called()
        mock_registry.conversations_table.delete_item.assert_not_called()

    @patch(
        "app.services.ui.conversation_deletion_service.get_approval_status",
        return_value="APPROVED",
    )
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_approved_approval_thread_can_be_deleted(self, mock_registry, _status):
        mock_registry._get_conversation_item.return_value = {"thread_id": "approved-thread"}
        mock_registry._user_pk.return_value = f"USER#{USER_ID}"
        mock_registry._conversation_sk.side_effect = lambda thread_id: f"CONV#{thread_id}"

        delete_owned_conversation("approved-thread")

        mock_registry.chat_agent.delete_thread.assert_called_once_with("approved-thread")
        mock_registry.rag_agent.delete_thread.assert_called_once_with("approved-thread")
        mock_registry.purchase_order_agent.delete_thread.assert_called_once_with(
            "approved-thread"
        )
        self.mock_delete_transcript.assert_called_once_with("approved-thread")

    @patch(
        "app.services.ui.conversation_deletion_service.get_approval_status",
        return_value="REJECTED",
    )
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_rejected_approval_thread_can_be_deleted(self, mock_registry, _status):
        mock_registry._get_conversation_item.return_value = {"thread_id": "rejected-thread"}
        mock_registry._user_pk.return_value = f"USER#{USER_ID}"
        mock_registry._conversation_sk.side_effect = lambda thread_id: f"CONV#{thread_id}"

        delete_owned_conversation("rejected-thread")

        mock_registry.chat_agent.delete_thread.assert_called_once_with("rejected-thread")
        mock_registry.rag_agent.delete_thread.assert_called_once_with("rejected-thread")
        mock_registry.purchase_order_agent.delete_thread.assert_called_once_with(
            "rejected-thread"
        )
        self.mock_delete_transcript.assert_called_once_with("rejected-thread")

    @patch(
        "app.services.ui.conversation_deletion_service.is_protected_thread",
        return_value=False,
    )
    @patch(
        "app.services.ui.conversation_deletion_service.list_approval_statuses",
        return_value={},
    )
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_other_user_conversations_are_not_deleted(
        self, mock_registry, _statuses, _protected
    ):
        mock_registry.list_conversations.return_value = _conversations("mine-only")
        mock_registry._get_conversation_item.return_value = {"thread_id": "mine-only"}
        mock_registry._user_pk.return_value = f"USER#{USER_ID}"
        mock_registry._conversation_sk.side_effect = lambda thread_id: f"CONV#{thread_id}"

        summary = delete_all_chat_history()

        self.assertEqual(summary["deleted_thread_ids"], ["mine-only"])
        mock_registry.chat_agent.delete_thread.assert_called_once_with("mine-only")
        mock_registry.rag_agent.delete_thread.assert_called_once_with("mine-only")
        mock_registry.purchase_order_agent.delete_thread.assert_called_once_with("mine-only")
        self.mock_delete_transcript.assert_called_once_with("mine-only")
        mock_registry.list_conversations.assert_called_once()

    @patch(
        "app.services.ui.conversation_deletion_service.list_approval_statuses",
        side_effect=ApprovalStatusUnverified("batch"),
    )
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_unverified_postgres_status_preserves_threads(self, mock_registry, _statuses):
        mock_registry.list_conversations.return_value = _conversations("t-1", "t-2")

        summary = delete_all_chat_history()

        self.assertEqual(summary["deleted_count"], 0)
        self.assertEqual(summary["protected_count"], 2)
        self.assertEqual(summary["protected_reason"], PROTECTED_REASON)
        self.assertEqual(summary["protected_thread_ids"], ["t-1", "t-2"])
        mock_registry.chat_agent.delete_thread.assert_not_called()
        mock_registry.rag_agent.delete_thread.assert_not_called()
        mock_registry.purchase_order_agent.delete_thread.assert_not_called()
        self.mock_delete_transcript.assert_not_called()
        mock_registry.conversations_table.delete_item.assert_not_called()

    @patch(
        "app.services.ui.conversation_deletion_service.is_protected_thread",
        return_value=False,
    )
    @patch(
        "app.services.ui.conversation_deletion_service.list_approval_statuses",
        return_value={"eligible": None},
    )
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_checkpoints_and_writes_deleted_together_via_checkpointer(
        self, mock_registry, _statuses, _protected
    ):
        mock_registry.list_conversations.return_value = _conversations("eligible")
        mock_registry._get_conversation_item.return_value = {"thread_id": "eligible"}
        mock_registry._user_pk.return_value = f"USER#{USER_ID}"
        mock_registry._conversation_sk.side_effect = lambda thread_id: f"CONV#{thread_id}"

        summary = delete_all_chat_history()

        self.assertEqual(summary["deleted_count"], 1)
        mock_registry.chat_agent.delete_thread.assert_called_once_with("eligible")
        mock_registry.rag_agent.delete_thread.assert_called_once_with("eligible")
        mock_registry.purchase_order_agent.delete_thread.assert_called_once_with("eligible")
        self.mock_delete_transcript.assert_called_once_with("eligible")
        mock_registry.conversations_table.delete_item.assert_called_once()

    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_thread_protected_if_it_becomes_pending_before_delete(self, mock_registry):
        mock_registry.list_conversations.return_value = _conversations("race-thread")
        mock_registry._get_conversation_item.return_value = {"thread_id": "race-thread"}

        with patch(
            "app.services.ui.conversation_deletion_service.list_approval_statuses",
            return_value={"race-thread": "APPROVED"},
        ), patch(
            "app.services.ui.conversation_deletion_service.get_approval_status",
            return_value="PENDING",
        ):
            summary = delete_all_chat_history()

        self.assertEqual(summary["deleted_count"], 0)
        self.assertEqual(summary["protected_thread_ids"], ["race-thread"])
        mock_registry.chat_agent.delete_thread.assert_not_called()
        mock_registry.rag_agent.delete_thread.assert_not_called()
        mock_registry.purchase_order_agent.delete_thread.assert_not_called()
        self.mock_delete_transcript.assert_not_called()

    @patch(
        "app.services.ui.conversation_deletion_service.list_approval_statuses",
        return_value={"plain": None, "pending": "PENDING", "approved": "APPROVED"},
    )
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_delete_all_summary_splits_deleted_and_protected(
        self, mock_registry, _statuses
    ):
        mock_registry.list_conversations.return_value = _conversations(
            "plain", "pending", "approved"
        )
        mock_registry._get_conversation_item.side_effect = (
            lambda thread_id: {"thread_id": thread_id}
        )
        mock_registry._user_pk.return_value = f"USER#{USER_ID}"
        mock_registry._conversation_sk.side_effect = lambda thread_id: f"CONV#{thread_id}"

        with patch(
            "app.services.ui.conversation_deletion_service.get_approval_status",
            side_effect=lambda thread_id: None if thread_id == "plain" else "APPROVED",
        ):
            summary = delete_all_chat_history()

        self.assertEqual(summary["deleted_count"], 2)
        self.assertEqual(summary["protected_count"], 1)
        self.assertEqual(set(summary["deleted_thread_ids"]), {"plain", "approved"})
        self.assertEqual(summary["protected_thread_ids"], ["pending"])
        self.assertEqual(
            mock_registry.chat_agent.delete_thread.call_args_list[0].args[0]
            in {"plain", "approved"},
            True,
        )
        self.assertNotIn(
            (("pending",),),
            [call.args for call in mock_registry.chat_agent.delete_thread.call_args_list],
        )
        self.assertNotIn(
            (("pending",),),
            [call.args for call in mock_registry.rag_agent.delete_thread.call_args_list],
        )


class ProtectedFlagTests(unittest.TestCase):
    @patch(
        "app.services.ui.conversation_deletion_service.get_approval_status",
        side_effect=ApprovalStatusUnverified("t"),
    )
    def test_unverified_status_is_protected(self, _status):
        self.assertTrue(is_protected_thread("t"))

    @patch(
        "app.services.ui.conversation_deletion_service.get_approval_status",
        return_value="PENDING",
    )
    def test_pending_is_protected(self, _status):
        self.assertTrue(is_protected_thread("t"))

    @patch(
        "app.services.ui.conversation_deletion_service.get_approval_status",
        return_value=None,
    )
    def test_missing_approval_is_not_protected(self, _status):
        self.assertFalse(is_protected_thread("t"))


class ConversationDeletionApiTests(unittest.TestCase):
    @patch(
        "app.api.ui_api._require_user",
        return_value={"user_id": "john", "full_name": "John", "role": "EMPLOYEE"},
    )
    @patch("app.api.ui_api.delete_all_conversations")
    def test_delete_all_endpoint_returns_summary(self, mock_delete_all, _user):
        from app.api.ui_api import remove_all_conversations

        mock_delete_all.return_value = {
            "deleted_count": 3,
            "protected_count": 1,
            "protected_reason": PROTECTED_REASON,
            "deleted_thread_ids": ["a", "b", "c"],
            "protected_thread_ids": ["p"],
        }
        result = remove_all_conversations(user_id="john")
        self.assertEqual(result["deleted_count"], 3)
        self.assertEqual(result["protected_count"], 1)
        self.assertEqual(result["protected_thread_ids"], ["p"])

    @patch(
        "app.api.ui_api._require_user",
        return_value={"user_id": "john", "full_name": "John", "role": "EMPLOYEE"},
    )
    @patch("app.api.ui_api.delete_conversation", side_effect=ConversationProtected("p"))
    def test_delete_one_endpoint_conflict_when_protected(self, _delete, _user):
        from fastapi import HTTPException

        from app.api.ui_api import remove_conversation

        with self.assertRaises(HTTPException) as raised:
            remove_conversation("p", user_id="john")
        self.assertEqual(raised.exception.status_code, 409)


class DeleteFailureTests(unittest.TestCase):
    def setUp(self):
        patcher = patch(
            "app.services.ui.conversation_deletion_service.conversation_transcript.delete_transcript"
        )
        self.mock_delete_transcript = patcher.start()
        self.addCleanup(patcher.stop)

    @patch("app.services.ui.conversation_deletion_service.require_owned_thread")
    @patch("app.services.ui.conversation_deletion_service.is_protected_thread", return_value=False)
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_checkpointer_failure_does_not_remove_registry(self, mock_registry, _protected, _owned):
        mock_registry._get_conversation_item.return_value = {"thread_id": "t-1"}
        mock_registry.chat_agent.delete_thread.side_effect = _client_error()

        with self.assertRaises(ConversationDeleteError):
            delete_owned_conversation("t-1")

        mock_registry.conversations_table.delete_item.assert_not_called()

    @patch(
        "app.services.ui.conversation_deletion_service.require_owned_thread",
        side_effect=ThreadAccessDenied("Conversation access denied."),
    )
    @patch("app.services.ui.conversation_deletion_service.conversation_registry")
    def test_unknown_registry_thread_is_not_found(self, mock_registry, _owned):
        with self.assertRaises(ConversationNotFound):
            delete_owned_conversation("missing")
        mock_registry.chat_agent.delete_thread.assert_not_called()
        mock_registry.rag_agent.delete_thread.assert_not_called()
        mock_registry.purchase_order_agent.delete_thread.assert_not_called()
        self.mock_delete_transcript.assert_not_called()


if __name__ == "__main__":
    unittest.main()
