import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.agent import purchase_order_orchestration as orchestration

AUTO_APPROVED = {
    "order_id": "PO-1101",
    "description": "Laptop",
    "amount": 3000.0,
    "status": "APPROVED",
    "auto_approval_eligible": True,
    "approval_path": "automatic",
    "employee_user_id": "john",
}

PENDING_APPROVAL = {
    "order_id": "PO-15000",
    "description": "Servers",
    "amount": 15000.0,
    "status": "APPROVAL_REQUIRED",
    "auto_approval_eligible": False,
    "approval_path": "human",
    "employee_user_id": "john",
    "approval": {
        "approval_id": "appr-1",
        "status": "PENDING",
        "thread_id": "po-approval:appr-1",
    },
}


class CreatePurchaseOrderWorkflowStartTests(unittest.TestCase):
    @patch(
        "app.services.agent.purchase_order_orchestration.ensure_approval_workflow_started",
        new_callable=AsyncMock,
    )
    @patch(
        "app.services.agent.purchase_order_orchestration.create_purchase_order",
        return_value=AUTO_APPROVED,
    )
    def test_below_10000_does_not_start_workflow(self, mock_create, mock_start):
        result = asyncio.run(
            orchestration.create_purchase_order_with_approval("Laptop", 3000)
        )
        mock_create.assert_called_once()
        mock_start.assert_not_awaited()
        self.assertEqual(result["status"], "APPROVED")
        self.assertNotIn("approval", result)

    @patch(
        "app.services.agent.purchase_order_orchestration.ensure_approval_workflow_started",
        new_callable=AsyncMock,
        return_value={
            "paused": True,
            "thread_id": "po-approval:appr-1",
            "approval_id": "appr-1",
        },
    )
    @patch(
        "app.services.agent.purchase_order_orchestration.create_purchase_order",
        return_value=PENDING_APPROVAL,
    )
    def test_at_or_above_10000_starts_workflow_after_commit(self, mock_create, mock_start):
        result = asyncio.run(
            orchestration.create_purchase_order_with_approval("Servers", 15000)
        )
        mock_create.assert_called_once_with("Servers", 15000)
        mock_start.assert_awaited_once_with("appr-1", "po-approval:appr-1")
        self.assertEqual(result["approval"]["status"], "PENDING")
        self.assertTrue(result["approval"]["workflow"]["started"])
        self.assertEqual(
            result["approval"]["workflow"]["thread_id"],
            "po-approval:appr-1",
        )
        self.assertNotIn("po-agent:", result["approval"]["workflow"]["thread_id"])

    @patch(
        "app.services.agent.purchase_order_orchestration.ensure_approval_workflow_started",
        new_callable=AsyncMock,
    )
    @patch(
        "app.services.agent.purchase_order_orchestration.create_purchase_order",
        side_effect=RuntimeError("forced failure"),
    )
    def test_failed_transaction_does_not_start_workflow(self, mock_create, mock_start):
        with self.assertRaises(RuntimeError):
            asyncio.run(
                orchestration.create_purchase_order_with_approval("Mainframe", 20000)
            )
        mock_create.assert_called_once()
        mock_start.assert_not_awaited()

    @patch(
        "app.services.agent.purchase_order_orchestration.ensure_approval_workflow_started",
        new_callable=AsyncMock,
        side_effect=RuntimeError("checkpoint unavailable"),
    )
    @patch(
        "app.services.agent.purchase_order_orchestration.create_purchase_order",
        return_value=PENDING_APPROVAL,
    )
    def test_workflow_start_failure_keeps_approval_retryable(
        self, mock_create, mock_start
    ):
        result = asyncio.run(
            orchestration.create_purchase_order_with_approval("Servers", 15000)
        )
        mock_create.assert_called_once()
        mock_start.assert_awaited_once()
        self.assertEqual(result["approval"]["approval_id"], "appr-1")
        self.assertEqual(result["approval"]["status"], "PENDING")
        self.assertFalse(result["approval"]["workflow"]["started"])
        self.assertTrue(result["approval"]["workflow"]["retryable"])

    @patch(
        "app.services.agent.purchase_order_orchestration.approval_workflow.start",
        new_callable=AsyncMock,
        return_value={"paused": True, "thread_id": "po-approval:appr-1"},
    )
    @patch(
        "app.services.agent.purchase_order_orchestration.approval_workflow.is_started",
        return_value=False,
    )
    def test_retry_starts_workflow_for_persisted_approval(self, mock_started, mock_start):
        result = asyncio.run(orchestration.retry_approval_workflow("appr-1"))
        mock_start.assert_awaited_once_with("appr-1", "po-approval:appr-1")
        self.assertTrue(result["paused"])

    @patch(
        "app.services.agent.purchase_order_orchestration.approval_workflow.start",
        new_callable=AsyncMock,
    )
    @patch(
        "app.services.agent.purchase_order_orchestration.approval_workflow.get_status",
        return_value={"paused": True, "thread_id": "po-approval:appr-1"},
    )
    @patch(
        "app.services.agent.purchase_order_orchestration.approval_workflow.is_started",
        return_value=True,
    )
    def test_retry_does_not_duplicate_started_workflow(
        self, _started, _status, mock_start
    ):
        result = asyncio.run(
            orchestration.ensure_approval_workflow_started("appr-1", "po-approval:appr-1")
        )
        mock_start.assert_not_awaited()
        self.assertTrue(result["paused"])


if __name__ == "__main__":
    unittest.main()
