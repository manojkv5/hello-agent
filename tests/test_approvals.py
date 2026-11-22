import asyncio
import os
import sys
import threading
import unittest
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dotenv import load_dotenv
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.api.ui_api import (
    ApprovalDecisionRequest,
    approvals_decision,
    approvals_history,
    approvals_my_orders,
    approvals_pending,
)
from app.workflows.approval_workflow import WorkflowNotPaused
from app.services.ui.approval_service import (
    DECIDE_APPROVAL_SQL,
    GET_APPROVAL_SQL,
    ApprovalAlreadyDecided,
    ApprovalNotAuthorized,
    decide_approval,
    list_approval_history,
    list_employee_orders,
    list_pending_approvals,
    record_approval_decision,
)


def _db_configured() -> bool:
    return all(
        os.getenv(name, "").strip()
        for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    )


class ApprovalLockSqlTests(unittest.TestCase):
    def test_get_approval_sql_locks_row_for_update(self):
        self.assertIn("FOR UPDATE", GET_APPROVAL_SQL)
        self.assertIn("AND status = 'PENDING'", DECIDE_APPROVAL_SQL)


class ApprovalApiTests(unittest.TestCase):
    @patch("app.api.ui_api.list_pending_approvals", return_value=[{"order_id": "PO-1001"}])
    @patch("app.api.ui_api.require_reviewer")
    @patch("app.api.ui_api._require_user", return_value={"user_id": "mary", "role": "APPROVER"})
    def test_pending_endpoint_for_approver(self, _user, _reviewer, _pending):
        result = approvals_pending(user_id="mary")
        self.assertEqual(result[0]["order_id"], "PO-1001")

    @patch("app.api.ui_api.require_reviewer", side_effect=ApprovalNotAuthorized("john"))
    @patch("app.api.ui_api._require_user", return_value={"user_id": "john", "role": "EMPLOYEE"})
    def test_pending_endpoint_rejects_employee(self, _user, _reviewer):
        with self.assertRaises(HTTPException) as raised:
            approvals_pending(user_id="john")
        self.assertEqual(raised.exception.status_code, 403)

    @patch("app.api.ui_api.list_employee_orders", return_value=[{"order_id": "PO-1001"}])
    @patch("app.api.ui_api._require_user", return_value={"user_id": "john", "role": "EMPLOYEE"})
    def test_my_orders_endpoint(self, _user, _orders):
        result = approvals_my_orders(user_id="john")
        self.assertEqual(result[0]["order_id"], "PO-1001")

    @patch(
        "app.api.ui_api.require_reviewer",
        side_effect=ApprovalNotAuthorized("john"),
    )
    @patch(
        "app.api.ui_api._require_user",
        return_value={"user_id": "john", "role": "EMPLOYEE"},
    )
    def test_decision_rejects_employee(self, _user, _reviewer):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(
                approvals_decision(
                    "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                    ApprovalDecisionRequest(user_id="john", decision="APPROVED"),
                )
            )
        self.assertEqual(raised.exception.status_code, 403)

    @patch(
        "app.api.ui_api.approval_workflow.resume",
        new_callable=AsyncMock,
        return_value={
            "approval_id": "a",
            "status": "APPROVED",
            "order_id": "PO-1001",
            "thread_id": "po-approval:a",
            "paused": False,
        },
    )
    @patch(
        "app.api.ui_api.load_approval_request",
        return_value={
            "approval_id": "a",
            "thread_id": "po-approval:a",
            "status": "PENDING",
        },
    )
    @patch(
        "app.api.ui_api.require_reviewer",
        return_value={"user_id": "mary", "full_name": "Mary", "role": "APPROVER"},
    )
    @patch(
        "app.api.ui_api._require_user",
        return_value={"user_id": "mary", "role": "APPROVER"},
    )
    def test_decision_approver_ok(self, _user, mock_reviewer, mock_load, mock_resume):
        result = asyncio.run(
            approvals_decision(
                "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                ApprovalDecisionRequest(user_id="mary", decision="APPROVED"),
            )
        )
        self.assertEqual(result["status"], "APPROVED")
        mock_resume.assert_awaited_once_with(
            "po-approval:a",
            "APPROVED",
            "mary",
            None,
        )
        mock_load.assert_called_once()
        mock_reviewer.assert_called_once_with("mary")

    @patch(
        "app.api.ui_api.approval_workflow.resume",
        new_callable=AsyncMock,
        side_effect=WorkflowNotPaused("po-approval:a"),
    )
    @patch(
        "app.api.ui_api.load_approval_request",
        return_value={"approval_id": "a", "thread_id": "po-approval:a", "status": "PENDING"},
    )
    @patch(
        "app.api.ui_api.require_reviewer",
        return_value={"user_id": "mary", "role": "APPROVER"},
    )
    @patch(
        "app.api.ui_api._require_user",
        return_value={"user_id": "mary", "role": "APPROVER"},
    )
    def test_decision_workflow_not_paused_is_conflict(
        self, _user, _reviewer, _load, _resume
    ):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(
                approvals_decision(
                    "a",
                    ApprovalDecisionRequest(user_id="mary", decision="APPROVED"),
                )
            )
        self.assertEqual(raised.exception.status_code, 409)


@unittest.skipUnless(_db_configured(), "PostgreSQL environment is not configured")
class LiveApprovalTests(unittest.TestCase):
    def setUp(self):
        from app.db import get_connection

        self.approval_id = str(uuid.uuid4())
        self.thread_id = f"test-thread-{self.approval_id}"
        with get_connection() as connection:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO approval_requests (
                            approval_id, order_id, employee_user_id,
                            conversation_id, thread_id, status
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            self.approval_id,
                            "PO-1004",
                            "john",
                            "test-conversation",
                            self.thread_id,
                            "PENDING",
                        ),
                    )

    def tearDown(self):
        from app.db import get_connection

        with get_connection() as connection:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM approval_requests WHERE approval_id = %s",
                        (self.approval_id,),
                    )
                    cursor.execute(
                        """
                        UPDATE purchase_orders
                        SET status = 'PENDING'
                        WHERE order_id = 'PO-1004'
                        """
                    )

    def test_pending_includes_inserted_request(self):
        pending = list_pending_approvals()
        ids = {item["approval_id"] for item in pending}
        self.assertIn(self.approval_id, ids)

    def test_john_cannot_approve(self):
        with self.assertRaises(ApprovalNotAuthorized):
            decide_approval(self.approval_id, "john", "APPROVED")
        pending_ids = {item["approval_id"] for item in list_pending_approvals()}
        self.assertIn(self.approval_id, pending_ids)

    def test_mary_can_approve_and_it_moves_to_history(self):
        result = decide_approval(self.approval_id, "mary", "APPROVED")
        self.assertEqual(result["status"], "APPROVED")
        self.assertEqual(result["approver_user_id"], "mary")

        pending_ids = {item["approval_id"] for item in list_pending_approvals()}
        self.assertNotIn(self.approval_id, pending_ids)

        history_ids = {item["approval_id"] for item in list_approval_history()}
        self.assertIn(self.approval_id, history_ids)
        saved = next(
            item
            for item in list_approval_history()
            if item["approval_id"] == self.approval_id
        )
        self.assertEqual(saved["status"], "APPROVED")
        self.assertEqual(saved["approver_name"], "Mary")

        with self.assertRaises(ApprovalAlreadyDecided):
            decide_approval(self.approval_id, "mary", "REJECTED")

        john_orders = list_employee_orders("john")
        match = next(
            item for item in john_orders if item["approval_id"] == self.approval_id
        )
        self.assertEqual(match["status"], "APPROVED")

    def test_mary_can_reject(self):
        from app.db import get_connection

        reject_id = str(uuid.uuid4())
        with get_connection() as connection:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO approval_requests (
                            approval_id, order_id, employee_user_id,
                            conversation_id, thread_id, status
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            reject_id,
                            "PO-1005",
                            "john",
                            "test-conversation",
                            f"test-thread-{reject_id}",
                            "PENDING",
                        ),
                    )
        try:
            result = decide_approval(reject_id, "mary", "REJECTED")
            self.assertEqual(result["status"], "REJECTED")
            history = list_approval_history()
            saved = next(item for item in history if item["approval_id"] == reject_id)
            self.assertEqual(saved["status"], "REJECTED")
        finally:
            from app.db import get_connection

            with get_connection() as connection:
                with connection:
                    with connection.cursor() as cursor:
                        cursor.execute(
                            "DELETE FROM approval_requests WHERE approval_id = %s",
                            (reject_id,),
                        )
                        cursor.execute(
                            """
                            UPDATE purchase_orders
                            SET status = 'PENDING'
                            WHERE order_id = 'PO-1005'
                            """
                        )


@unittest.skipUnless(_db_configured(), "PostgreSQL environment is not configured")
class LiveConcurrentApprovalTests(unittest.TestCase):
    def setUp(self):
        from app.db import get_connection

        approval_uuid = uuid.uuid4()
        self.approval_id = str(approval_uuid)
        self.order_id = f"PO-C{approval_uuid.hex[:8].upper()}"
        self.thread_id = f"po-approval:{self.approval_id}"
        with get_connection() as connection:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO purchase_orders (order_id, description, amount, status)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (self.order_id, "Concurrency lock test", 15000, "APPROVAL_REQUIRED"),
                    )
                    cursor.execute(
                        """
                        INSERT INTO approval_requests (
                            approval_id, order_id, employee_user_id,
                            conversation_id, thread_id, status
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            self.approval_id,
                            self.order_id,
                            "john",
                            "test-conversation",
                            self.thread_id,
                            "PENDING",
                        ),
                    )

    def tearDown(self):
        from app.db import get_connection

        with get_connection() as connection:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM approval_requests WHERE approval_id = %s",
                        (self.approval_id,),
                    )
                    cursor.execute(
                        "DELETE FROM purchase_orders WHERE order_id = %s",
                        (self.order_id,),
                    )

    def test_only_one_concurrent_decision_can_succeed(self):
        barrier = threading.Barrier(2)
        successes = []
        conflicts = []

        def decide(status):
            barrier.wait()
            try:
                successes.append(
                    record_approval_decision(self.approval_id, status, "mary")
                )
            except ApprovalAlreadyDecided:
                conflicts.append(status)

        first = threading.Thread(target=decide, args=("APPROVED",))
        second = threading.Thread(target=decide, args=("REJECTED",))
        first.start()
        second.start()
        first.join()
        second.join()

        self.assertEqual(len(successes), 1)
        self.assertEqual(len(conflicts), 1)
        self.assertIn(successes[0]["status"], {"APPROVED", "REJECTED"})
        saved = next(
            item
            for item in list_approval_history()
            if item["approval_id"] == self.approval_id
        )
        self.assertEqual(saved["status"], successes[0]["status"])


if __name__ == "__main__":
    unittest.main()
