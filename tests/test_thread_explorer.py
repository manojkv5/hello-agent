import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import HTTPException

from app.api.ui_api import admin_thread, admin_threads
from app.services.ui.thread_explorer_service import (
    PENDING_NOT_STARTED,
    ThreadNotFound,
    classify_agent,
    get_thread,
    list_threads,
    po_agent_thread_id,
)


def _exists(*thread_ids):
    existing = set(thread_ids)

    def _checkpoint_exists(thread_id):
        return thread_id in existing

    return _checkpoint_exists


def _conversation(thread_id, user_id="local-user", last_activity="2026-01-02T00:00:00"):
    return {
        "PK": f"USER#{user_id}",
        "SK": f"CONV#{thread_id}",
        "thread_id": thread_id,
        "last_activity": last_activity,
    }


def _approval(**overrides):
    row = {
        "approval_id": "appr-1",
        "order_id": "PO-1005",
        "employee_user_id": "john",
        "conversation_id": "conv-1",
        "thread_id": "po-approval:appr-1",
        "status": "PENDING",
        "requested_at": "2026-01-03T00:00:00",
        "order_status": "APPROVAL_REQUIRED",
    }
    row.update(overrides)
    return row


class ThreadClassificationTests(unittest.TestCase):
    def test_classifies_chat_po_and_approval(self):
        self.assertEqual(classify_agent("abc-123"), "chat")
        self.assertEqual(classify_agent("po-agent:abc-123"), "purchase_order")
        self.assertEqual(classify_agent("po-approval:uuid"), "approval")
        self.assertEqual(classify_agent("rag-agent:abc-123"), "rag")
        self.assertEqual(po_agent_thread_id("abc-123"), "po-agent:abc-123")


class ThreadInventoryTests(unittest.TestCase):
    @patch(
        "app.services.ui.thread_explorer_service.checkpoint_exists",
        side_effect=_exists("conv-chat"),
    )
    @patch(
        "app.services.ui.thread_explorer_service._load_approvals",
        return_value=[],
    )
    @patch(
        "app.services.ui.thread_explorer_service._scan_conversations",
        return_value=[_conversation("conv-chat", "local-user")],
    )
    def test_chat_thread_display(self, _scan, _approvals, _exists_fn):
        rows = list_threads()
        self.assertEqual([item["agent_type"] for item in rows], ["chat"])
        chat = rows[0]
        self.assertEqual(chat["thread_id"], "conv-chat")
        self.assertEqual(chat["user_id"], "local-user")
        self.assertEqual(chat["conversation_id"], "conv-chat")
        self.assertEqual(chat["status"], "Active")

    @patch(
        "app.services.ui.thread_explorer_service.checkpoint_exists",
        side_effect=_exists("john-chat", "mary-chat", "legacy-chat"),
    )
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[])
    @patch(
        "app.services.ui.thread_explorer_service._scan_conversations",
        return_value=[
            _conversation("john-chat", "john"),
            _conversation("mary-chat", "mary"),
            _conversation("legacy-chat", "local-user"),
        ],
    )
    def test_chat_threads_keep_registry_user_ids(self, _scan, _approvals, _exists_fn):
        rows = {
            item["thread_id"]: item
            for item in list_threads()
            if item["agent_type"] == "chat"
        }
        self.assertEqual(rows["john-chat"]["user_id"], "john")
        self.assertEqual(rows["mary-chat"]["user_id"], "mary")
        self.assertEqual(rows["legacy-chat"]["user_id"], "local-user")
        self.assertFalse(any(item["agent_type"] == "purchase_order" for item in list_threads()))

    @patch(
        "app.services.ui.thread_explorer_service.checkpoint_exists",
        side_effect=_exists("new-john"),
    )
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[])
    def test_stored_user_id_attribute_is_preferred_over_pk(self, _approvals, _exists_fn):
        with patch(
            "app.services.ui.thread_explorer_service._scan_conversations",
            return_value=[
                {
                    "PK": "USER#local-user",
                    "SK": "CONV#new-john",
                    "thread_id": "new-john",
                    "user_id": "john",
                    "last_activity": "2026-01-02T00:00:00",
                }
            ],
        ):
            rows = list_threads()
        chat = next(item for item in rows if item["thread_id"] == "new-john")
        self.assertEqual(chat["user_id"], "john")

    @patch(
        "app.services.ui.thread_explorer_service.checkpoint_exists",
        side_effect=_exists("conv-1", "po-agent:conv-1"),
    )
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[])
    @patch(
        "app.services.ui.thread_explorer_service._scan_conversations",
        return_value=[_conversation("conv-1")],
    )
    def test_po_agent_thread_display(self, _scan, _approvals, _exists_fn):
        rows = list_threads()
        po_row = next(item for item in rows if item["agent_type"] == "purchase_order")
        self.assertEqual(po_row["thread_id"], "po-agent:conv-1")
        self.assertEqual(po_row["conversation_id"], "conv-1")
        self.assertEqual(po_row["status"], "Active")

    @patch("app.services.ui.thread_explorer_service.checkpoint_exists", return_value=True)
    @patch(
        "app.services.ui.thread_explorer_service._load_approvals",
        return_value=[_approval()],
    )
    @patch("app.services.ui.thread_explorer_service._scan_conversations", return_value=[])
    def test_approval_thread_linked_to_conversation_and_order(self, _scan, _approvals, _exists):
        rows = list_threads()
        approval = rows[0]
        self.assertEqual(approval["agent_type"], "approval")
        self.assertEqual(approval["conversation_id"], "conv-1")
        self.assertEqual(approval["order_id"], "PO-1005")
        self.assertEqual(approval["approval_id"], "appr-1")
        self.assertEqual(approval["user_id"], "john")

    @patch("app.services.ui.thread_explorer_service.checkpoint_exists", return_value=False)
    @patch(
        "app.services.ui.thread_explorer_service._load_approvals",
        return_value=[_approval()],
    )
    @patch("app.services.ui.thread_explorer_service._scan_conversations", return_value=[])
    def test_pending_approval_without_checkpoint(self, _scan, _approvals, _exists):
        rows = list_threads()
        self.assertEqual(rows[0]["status"], PENDING_NOT_STARTED)


class ThreadInventoryScenarioTests(unittest.TestCase):
    @patch(
        "app.services.ui.thread_explorer_service.checkpoint_exists",
        side_effect=_exists("john-langgraph"),
    )
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[])
    @patch(
        "app.services.ui.thread_explorer_service._scan_conversations",
        return_value=[_conversation("john-langgraph", "john")],
    )
    def test_scenario_a_chat_only_when_no_po_checkpoint(self, _scan, _approvals, _exists_fn):
        rows = list_threads()
        self.assertEqual([item["agent_type"] for item in rows], ["chat"])
        self.assertEqual(rows[0]["thread_id"], "john-langgraph")
        self.assertEqual(rows[0]["user_id"], "john")

    @patch(
        "app.services.ui.thread_explorer_service.checkpoint_exists",
        side_effect=_exists("john-po-3000", "po-agent:john-po-3000"),
    )
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[])
    @patch(
        "app.services.ui.thread_explorer_service._scan_conversations",
        return_value=[_conversation("john-po-3000", "john")],
    )
    def test_scenario_b_chat_and_po_when_po_checkpoint_exists(
        self, _scan, _approvals, _exists_fn
    ):
        rows = list_threads()
        by_agent = {item["agent_type"]: item for item in rows}
        self.assertEqual(set(by_agent), {"chat", "purchase_order"})
        self.assertEqual(by_agent["chat"]["thread_id"], "john-po-3000")
        self.assertEqual(by_agent["purchase_order"]["thread_id"], "po-agent:john-po-3000")
        self.assertTrue(by_agent["purchase_order"]["has_checkpoint"])

    @patch(
        "app.services.ui.thread_explorer_service.checkpoint_exists",
        side_effect=_exists("john-po-15000", "po-agent:john-po-15000"),
    )
    @patch(
        "app.services.ui.thread_explorer_service._load_approvals",
        return_value=[
            _approval(
                conversation_id="john-po-15000",
                thread_id="po-approval:appr-15000",
                order_id="PO-15000",
                approval_id="appr-15000",
            )
        ],
    )
    @patch(
        "app.services.ui.thread_explorer_service._scan_conversations",
        return_value=[_conversation("john-po-15000", "john")],
    )
    def test_scenario_c_approval_workflow_without_approval_checkpoint(
        self, _scan, _approvals, _exists_fn
    ):
        rows = list_threads()
        by_agent = {item["agent_type"]: item for item in rows}
        self.assertEqual(set(by_agent), {"chat", "purchase_order", "approval"})
        self.assertEqual(by_agent["approval"]["thread_id"], "po-approval:appr-15000")
        self.assertEqual(by_agent["approval"]["status"], PENDING_NOT_STARTED)
        self.assertFalse(by_agent["approval"]["has_checkpoint"])
        self.assertEqual(by_agent["approval"]["order_id"], "PO-15000")

    @patch(
        "app.services.ui.thread_explorer_service.checkpoint_exists",
        side_effect=_exists(
            "john-po-15000",
            "po-agent:john-po-15000",
            "po-approval:appr-15000",
        ),
    )
    @patch(
        "app.services.ui.thread_explorer_service._load_approvals",
        return_value=[
            _approval(
                conversation_id="john-po-15000",
                thread_id="po-approval:appr-15000",
                order_id="PO-15000",
                approval_id="appr-15000",
            )
        ],
    )
    @patch(
        "app.services.ui.thread_explorer_service._scan_conversations",
        return_value=[_conversation("john-po-15000", "john")],
    )
    def test_scenario_c_approval_checkpoint_only_when_saved(
        self, _scan, _approvals, _exists_fn
    ):
        rows = list_threads()
        approval = next(item for item in rows if item["agent_type"] == "approval")
        self.assertEqual(approval["status"], "Pending")
        self.assertTrue(approval["has_checkpoint"])
        self.assertEqual(
            len([item for item in rows if item["agent_type"] == "approval"]),
            1,
        )


class ThreadDetailTests(unittest.TestCase):
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[_approval()])
    @patch("app.services.ui.thread_explorer_service.checkpoint_exists", return_value=False)
    def test_pending_detail_is_not_started_not_error(self, _exists, _approvals):
        result = get_thread("po-approval:appr-1")
        self.assertEqual(result["checkpoint_status"], "not_started")
        self.assertEqual(result["status"], PENDING_NOT_STARTED)
        self.assertEqual(result["messages"], [])
        self.assertEqual(result["order_id"], "PO-1005")

    @patch("app.services.ui.thread_explorer_service._scan_conversations", return_value=[])
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[])
    @patch("app.services.ui.thread_explorer_service.checkpoint_exists", return_value=False)
    def test_missing_unknown_thread_is_not_found(self, _exists, _approvals, _scan):
        with self.assertRaises(ThreadNotFound):
            get_thread("missing-thread")

    @patch(
        "app.services.ui.thread_explorer_service._scan_conversations",
        return_value=[_conversation("john-langgraph", "john")],
    )
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[])
    @patch("app.services.ui.thread_explorer_service.checkpoint_exists", return_value=False)
    def test_po_thread_without_checkpoint_is_not_found(self, _exists, _approvals, _scan):
        with self.assertRaises(ThreadNotFound):
            get_thread("po-agent:john-langgraph")

    @patch("app.services.ui.thread_explorer_service._latest_messages")
    @patch("app.services.ui.thread_explorer_service.list_checkpoint_snapshots")
    @patch("app.services.ui.thread_explorer_service._load_approvals", return_value=[])
    @patch("app.services.ui.thread_explorer_service.checkpoint_exists", return_value=True)
    def test_thread_detail_retrieval(self, _exists, _approvals, mock_history, mock_messages):
        mock_history.return_value = [
            {
                "checkpoint_id": "cp-1",
                "timestamp": "t",
                "metadata": {},
                "message_count": 1,
                "values": {"messages": []},
                "next": [],
                "tasks": [],
            }
        ]
        mock_messages.return_value = ("cp-1", [
            {"role": "user", "type": "human", "text": "hello"}
        ])
        result = get_thread("conv-chat")
        self.assertEqual(result["checkpoint_status"], "ready")
        self.assertEqual(result["checkpoint_id"], "cp-1")
        self.assertEqual(result["messages"][0]["text"], "hello")
        self.assertEqual(result["checkpoints"][0]["checkpoint_id"], "cp-1")


class ThreadExplorerApiTests(unittest.TestCase):
    @patch("app.api.ui_api.list_threads", return_value=[{"thread_id": "t-1", "agent_type": "chat"}])
    def test_admin_threads_endpoint(self, mock_list):
        result = admin_threads(user_id="john", agent_type="chat")
        self.assertEqual(result[0]["thread_id"], "t-1")
        mock_list.assert_called_once()

    @patch("app.api.ui_api.get_thread", return_value={"thread_id": "t-1", "messages": []})
    def test_admin_thread_endpoint(self, mock_get):
        result = admin_thread("t-1")
        self.assertEqual(result["thread_id"], "t-1")
        mock_get.assert_called_once_with("t-1")

    @patch("app.api.ui_api.get_thread", side_effect=ThreadNotFound("missing"))
    def test_admin_thread_not_found(self, _get):
        with self.assertRaises(HTTPException) as raised:
            admin_thread("missing")
        self.assertEqual(raised.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
