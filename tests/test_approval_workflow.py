import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver

from app.services.ui.approval_service import (
    ApprovalAlreadyDecided,
    ApprovalNotFound,
    InvalidApprovalDecision,
)
from app.workflows import approval_workflow
from app.workflows.approval_workflow import (
    WorkflowNotFound,
    WorkflowNotPaused,
)

PENDING_ROW = {
    "approval_id": "appr-1",
    "order_id": "PO-15000",
    "status": "PENDING",
    "thread_id": "po-approval:appr-1",
    "employee_user_id": "john",
    "description": "Servers",
    "amount": 15000.0,
    "order_status": "APPROVAL_REQUIRED",
}


class ApprovalWorkflowGraphTests(unittest.TestCase):
    def setUp(self):
        approval_workflow._checkpointer = InMemorySaver()
        approval_workflow._graph = None
        asyncio.run(approval_workflow.initialize())

    def tearDown(self):
        approval_workflow._graph = None

    def test_graph_has_required_nodes_and_edges(self):
        graph = approval_workflow._require_graph()
        self.assertIn("load_approval", graph.nodes)
        self.assertIn("wait_for_decision", graph.nodes)
        self.assertIn("save_decision", graph.nodes)

    def test_uses_shared_dynamodb_table_constants(self):
        self.assertEqual(approval_workflow.CHECKPOINT_TABLE, "hello-agent-checkpoints")
        self.assertEqual(approval_workflow.CHECKPOINT_REGION, "us-east-1")
        self.assertEqual(
            approval_workflow.approval_thread_id("appr-1"),
            "po-approval:appr-1",
        )

    @patch(
        "app.workflows.approval_workflow.load_approval_request",
        return_value=PENDING_ROW,
    )
    def test_start_pauses_before_saving(self, _load):
        with patch("app.workflows.approval_workflow.record_approval_decision") as save:
            result = asyncio.run(
                approval_workflow.start("appr-1", "po-approval:appr-1")
            )
        save.assert_not_called()
        self.assertTrue(result["paused"])
        self.assertEqual(result["thread_id"], "po-approval:appr-1")
        self.assertEqual(result["order_id"], "PO-15000")
        self.assertIn("wait_for_decision", result["next"])
        self.assertTrue(approval_workflow.is_started("po-approval:appr-1"))

    def test_empty_checkpoint_is_not_started(self):
        self.assertFalse(approval_workflow.is_started("po-approval:missing"))

    @patch(
        "app.workflows.approval_workflow.load_approval_request",
        return_value=PENDING_ROW,
    )
    def test_repeated_start_returns_existing_checkpoint(self, mock_load):
        first = asyncio.run(
            approval_workflow.start("appr-1", "po-approval:appr-1")
        )
        graph = approval_workflow._require_graph()
        with patch.object(graph, "ainvoke", wraps=graph.ainvoke) as mock_invoke:
            second = asyncio.run(
                approval_workflow.start("appr-1", "po-approval:appr-1")
            )
        mock_invoke.assert_not_called()
        self.assertGreaterEqual(mock_load.call_count, 2)
        self.assertTrue(first["paused"])
        self.assertTrue(second["paused"])
        self.assertEqual(second["thread_id"], first["thread_id"])
        self.assertEqual(second["approval_id"], "appr-1")

    @patch(
        "app.workflows.approval_workflow.record_approval_decision",
        return_value={
            "approval_id": "appr-1",
            "order_id": "PO-15000",
            "status": "APPROVED",
            "approver_user_id": "mary",
            "decided_at": "2026-11-09T00:00:00+00:00",
        },
    )
    @patch(
        "app.workflows.approval_workflow.load_approval_request",
        return_value=PENDING_ROW,
    )
    def test_resume_saves_human_decision(self, _load, mock_save):
        asyncio.run(approval_workflow.start("appr-1", "po-approval:appr-1"))
        result = asyncio.run(
            approval_workflow.resume(
                "po-approval:appr-1",
                "APPROVED",
                "mary",
                "Looks good",
            )
        )
        mock_save.assert_called_once_with("appr-1", "APPROVED", "mary", "Looks good")
        self.assertFalse(result["paused"])
        self.assertEqual(result["status"], "APPROVED")
        self.assertEqual(result["values"]["approver_user_id"], "mary")
        self.assertEqual(result["thread_id"], "po-approval:appr-1")
        self.assertTrue(approval_workflow.is_started("po-approval:appr-1"))

    @patch("app.workflows.approval_workflow.record_approval_decision")
    def test_resume_missing_checkpoint_raises(self, mock_save):
        with self.assertRaises(WorkflowNotFound):
            asyncio.run(
                approval_workflow.resume("po-approval:missing", "APPROVED", "mary")
            )
        mock_save.assert_not_called()

    @patch(
        "app.workflows.approval_workflow.record_approval_decision",
        return_value={
            "approval_id": "appr-1",
            "order_id": "PO-15000",
            "status": "APPROVED",
            "approver_user_id": "mary",
            "decided_at": "2026-11-09T00:00:00+00:00",
        },
    )
    @patch(
        "app.workflows.approval_workflow.load_approval_request",
        return_value=PENDING_ROW,
    )
    def test_resume_when_not_paused_raises(self, _load, mock_save):
        asyncio.run(approval_workflow.start("appr-1", "po-approval:appr-1"))
        asyncio.run(approval_workflow.resume("po-approval:appr-1", "APPROVED", "mary"))
        with self.assertRaises(WorkflowNotPaused):
            asyncio.run(
                approval_workflow.resume("po-approval:appr-1", "REJECTED", "mary")
            )
        self.assertEqual(mock_save.call_count, 1)

    @patch("app.workflows.approval_workflow.record_approval_decision")
    @patch("app.workflows.approval_workflow.load_approval_request")
    def test_resume_already_decided_approval_raises(self, mock_load, mock_save):
        mock_load.return_value = PENDING_ROW
        asyncio.run(approval_workflow.start("appr-1", "po-approval:appr-1"))
        mock_load.return_value = {**PENDING_ROW, "status": "APPROVED"}
        with self.assertRaises(ApprovalAlreadyDecided):
            asyncio.run(
                approval_workflow.resume("po-approval:appr-1", "APPROVED", "mary")
            )
        mock_save.assert_not_called()

    @patch("app.workflows.approval_workflow.record_approval_decision")
    @patch(
        "app.workflows.approval_workflow.load_approval_request",
        return_value=PENDING_ROW,
    )
    def test_invalid_resume_decision_does_not_save(self, _load, mock_save):
        asyncio.run(approval_workflow.start("appr-1", "po-approval:appr-1"))
        with self.assertRaises(InvalidApprovalDecision):
            asyncio.run(
                approval_workflow.resume("po-approval:appr-1", "MAYBE", "mary")
            )
        mock_save.assert_not_called()

    @patch(
        "app.workflows.approval_workflow.load_approval_request",
        side_effect=ApprovalNotFound("missing"),
    )
    def test_start_missing_approval_does_not_pause(self, _load):
        with self.assertRaises(ApprovalNotFound):
            asyncio.run(approval_workflow.start("missing", "po-approval:missing"))

    @patch(
        "app.workflows.approval_workflow.load_approval_request",
        return_value={**PENDING_ROW, "status": "APPROVED"},
    )
    def test_start_already_decided_is_rejected(self, _load):
        with self.assertRaises(ApprovalAlreadyDecided):
            asyncio.run(approval_workflow.start("appr-1", "po-approval:appr-1"))


class ApprovalWorkflowResumeRejectedTests(unittest.TestCase):
    def setUp(self):
        approval_workflow._checkpointer = InMemorySaver()
        approval_workflow._graph = None
        asyncio.run(approval_workflow.initialize())

    def tearDown(self):
        approval_workflow._graph = None

    @patch(
        "app.workflows.approval_workflow.record_approval_decision",
        return_value={
            "approval_id": "appr-1",
            "order_id": "PO-15000",
            "status": "REJECTED",
            "approver_user_id": "mary",
            "decided_at": "2026-11-09T00:00:00+00:00",
        },
    )
    @patch(
        "app.workflows.approval_workflow.load_approval_request",
        return_value=PENDING_ROW,
    )
    def test_resume_rejected_uses_same_thread(self, _load, mock_save):
        asyncio.run(approval_workflow.start("appr-1", "po-approval:appr-1"))
        result = asyncio.run(
            approval_workflow.resume("po-approval:appr-1", "rejected", "mary")
        )
        mock_save.assert_called_once_with("appr-1", "REJECTED", "mary", None)
        self.assertEqual(result["status"], "REJECTED")
        self.assertFalse(result["paused"])


if __name__ == "__main__":
    unittest.main()
