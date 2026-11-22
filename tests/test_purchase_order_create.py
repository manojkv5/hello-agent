import asyncio
import json
import sys
import unittest
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import identity
from app.services.agent.purchase_order_service import (
    SEQUENCE_FLOOR,
    EmployeeIdentityRequired,
    InvalidPurchaseOrderAmount,
    InvalidPurchaseOrderDescription,
    create_purchase_order,
    ensure_purchase_order_id_sequence,
    order_status_for_amount,
    sequence_sync_last_value,
)
from app.tools.purchase_order_tools import create_purchase_order_tool


class _FakeCursor:
    def __init__(self, order_ids, fail_on=None):
        self._order_ids = list(order_ids)
        self.fail_on = fail_on
        self.statements = []
        self.row = None

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("forced failure")
        if "nextval" in sql:
            self.row = {"order_id": self._order_ids.pop(0)}
        else:
            self.row = None

    def fetchone(self):
        return self.row

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.committed = False
        self.rolled_back = False

    def cursor(self, row_factory=None):
        return self._cursor

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_args):
        if exc_type:
            self.rolled_back = True
        else:
            self.committed = True
        return False


def _connection_patch(cursor, holder):
    @contextmanager
    def fake_connection():
        connection = _FakeConnection(cursor)
        holder.append(connection)
        yield connection

    return fake_connection


class _SequenceSetupCursor(_FakeCursor):
    def __init__(self, max_po, last_value, is_called):
        super().__init__([])
        self.max_po = max_po
        self.last_value = last_value
        self.is_called = is_called
        self.set_values = []

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        if "MAX(" in sql:
            self.row = {"max_po": self.max_po}
        elif "is_called" in sql:
            self.row = {"last_value": self.last_value, "is_called": self.is_called}
        elif "setval" in sql:
            self.set_values.append(params[0])
            self.row = {"setval": params[0]}
        else:
            self.row = None


class SequenceSyncValueTests(unittest.TestCase):
    def test_never_called_sequence_keeps_start_value(self):
        self.assertEqual(
            sequence_sync_last_value(1005, 1006, False),
            SEQUENCE_FLOOR,
        )

    def test_existing_po_numbers_advance_never_called_sequence(self):
        self.assertEqual(sequence_sync_last_value(1010, 1006, False), 1010)

    def test_already_advanced_sequence_is_not_rewound(self):
        self.assertEqual(sequence_sync_last_value(1005, 1088, True), 1088)

    def test_repeated_setup_keeps_the_greater_value(self):
        first = sequence_sync_last_value(1005, 1006, False)
        second = sequence_sync_last_value(1005, 1040, True)
        self.assertEqual(first, SEQUENCE_FLOOR)
        self.assertEqual(second, 1040)
        self.assertGreater(second, first)


def _as_john():
    return identity.current_user.set(
        {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
    )


class CreatePurchaseOrderServiceTests(unittest.TestCase):
    def tearDown(self):
        identity.current_user.set(None)
        identity.current_thread_id.set(None)
        identity.current_conversation_id.set(None)

    def _create(self, description, amount, order_ids=("PO-1006",), fail_on=None):
        cursor = _FakeCursor(order_ids, fail_on=fail_on)
        holder = []
        token = _as_john()
        try:
            with patch(
                "app.services.agent.purchase_order_service.get_active_user",
                return_value={"user_id": "john", "full_name": "John", "role": "EMPLOYEE"},
            ), patch(
                "app.services.agent.purchase_order_service.get_connection",
                _connection_patch(cursor, holder),
            ):
                result = create_purchase_order(description, amount)
        finally:
            identity.current_user.reset(token)
        return result, cursor, holder[0]

    def test_create_order_below_10000_is_approved(self):
        result, cursor, connection = self._create("Office chairs", "2500.00")
        self.assertEqual(result["order_id"], "PO-1006")
        self.assertEqual(result["status"], "APPROVED")
        self.assertTrue(result["auto_approval_eligible"])
        self.assertEqual(result["employee_user_id"], "john")
        self.assertNotIn("approval", result)
        self.assertTrue(connection.committed)
        self.assertFalse(any("approval_requests" in sql for sql, _ in cursor.statements))

    def test_create_order_exactly_10000_requires_approval(self):
        result, cursor, _connection = self._create("Server rack", Decimal("10000.00"))
        self.assertEqual(result["status"], "APPROVAL_REQUIRED")
        self.assertFalse(result["auto_approval_eligible"])
        self.assertEqual(result["approval"]["status"], "PENDING")
        self.assertTrue(any("approval_requests" in sql for sql, _ in cursor.statements))

    def test_create_order_above_10000_creates_approval_request(self):
        identity.current_conversation_id.set("employee-conv-1")
        identity.current_thread_id.set("po-agent:employee-conv-1")
        result, cursor, _connection = self._create("Enterprise license", 15000)
        self.assertEqual(result["status"], "APPROVAL_REQUIRED")
        self.assertEqual(result["employee_user_id"], "john")
        self.assertTrue(result["approval"]["thread_id"].startswith("po-approval:"))
        self.assertEqual(
            result["approval"]["thread_id"],
            f"po-approval:{result['approval']['approval_id']}",
        )
        insert = next(params for sql, params in cursor.statements if params and len(params) == 5)
        self.assertEqual(insert[1], "PO-1006")
        self.assertEqual(insert[2], "john")
        self.assertEqual(insert[3], "employee-conv-1")
        self.assertNotIn("po-agent:", insert[3])

    def test_stores_original_conversation_id_not_checkpoint_id(self):
        identity.current_conversation_id.set("abc-original")
        identity.current_thread_id.set("po-agent:abc-original")
        _result, cursor, _connection = self._create("Enterprise license", 15000)
        insert = next(params for sql, params in cursor.statements if params and len(params) == 5)
        self.assertEqual(insert[3], "abc-original")
        self.assertNotEqual(insert[3], "po-agent:abc-original")

    def test_approval_attempts_use_distinct_thread_ids(self):
        first, _cursor, _connection = self._create("License A", 15000)
        second, _cursor, _connection = self._create(
            "License B", 16000, order_ids=("PO-1007",)
        )
        self.assertNotEqual(
            first["approval"]["approval_id"], second["approval"]["approval_id"]
        )
        self.assertNotEqual(
            first["approval"]["thread_id"], second["approval"]["thread_id"]
        )
        self.assertEqual(
            first["approval"]["thread_id"],
            f"po-approval:{first['approval']['approval_id']}",
        )

    def test_unique_po_numbers_come_from_sequence(self):
        first, cursor, _connection = self._create(
            "Item A", 10, order_ids=["PO-1006", "PO-1007"]
        )
        self.assertEqual(first["order_id"], "PO-1006")
        joined = " ".join(sql for sql, _ in cursor.statements)
        self.assertIn("nextval", joined)
        self.assertNotIn("MAX(", joined)
        self.assertNotIn("CREATE SEQUENCE", joined)

        second, _cursor, _connection = self._create("Item B", 20, order_ids=["PO-1007"])
        self.assertEqual(second["order_id"], "PO-1007")
        self.assertNotEqual(first["order_id"], second["order_id"])

    def test_sequence_setup_starts_after_existing_po_numbers(self):
        cursor = _SequenceSetupCursor(max_po=1010, last_value=1006, is_called=False)
        ensure_purchase_order_id_sequence(cursor)
        self.assertEqual(cursor.set_values, [1010])
        self.assertTrue(any("CREATE SEQUENCE" in sql for sql, _ in cursor.statements))
        self.assertTrue(any("setval" in sql for sql, _ in cursor.statements))

    def test_repeated_setup_does_not_move_sequence_backwards(self):
        first = _SequenceSetupCursor(max_po=1005, last_value=1006, is_called=False)
        ensure_purchase_order_id_sequence(first)
        self.assertEqual(first.set_values, [SEQUENCE_FLOOR])

        second = _SequenceSetupCursor(max_po=1005, last_value=1040, is_called=True)
        ensure_purchase_order_id_sequence(second)
        self.assertEqual(second.set_values, [1040])
        self.assertGreater(second.set_values[0], first.set_values[0])

    def test_already_advanced_sequence_is_preserved(self):
        cursor = _SequenceSetupCursor(max_po=1005, last_value=1088, is_called=True)
        ensure_purchase_order_id_sequence(cursor)
        self.assertEqual(cursor.set_values, [1088])

    def test_concurrent_creates_use_distinct_nextval_ids(self):
        from threading import Lock, Thread

        counter = {"value": 1005}
        lock = Lock()
        created = []
        errors = []

        class _SeqCursor(_FakeCursor):
            def execute(self, sql, params=None):
                self.statements.append((sql, params))
                if "nextval" in sql:
                    with lock:
                        counter["value"] += 1
                        self.row = {"order_id": f"PO-{counter['value']}"}
                else:
                    self.row = None

        def worker():
            cursor = _SeqCursor([])
            holder = []
            token = _as_john()
            try:
                with patch(
                    "app.services.agent.purchase_order_service.get_active_user",
                    return_value={
                        "user_id": "john",
                        "full_name": "John",
                        "role": "EMPLOYEE",
                    },
                ), patch(
                    "app.services.agent.purchase_order_service.get_connection",
                    _connection_patch(cursor, holder),
                ):
                    created.append(create_purchase_order("Concurrent item", 50))
            except Exception as exc:
                errors.append(exc)
            finally:
                identity.current_user.reset(token)

        threads = [Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        order_ids = [item["order_id"] for item in created]
        self.assertEqual(len(order_ids), 8)
        self.assertEqual(len(set(order_ids)), 8)
        self.assertTrue(all(item.startswith("PO-") for item in order_ids))
        numbers = [int(item.split("-")[1]) for item in order_ids]
        self.assertTrue(all(number > 1005 for number in numbers))

    def test_missing_description_is_invalid(self):
        with self.assertRaises(InvalidPurchaseOrderDescription):
            self._create("   ", 100)

    def test_invalid_and_non_positive_amounts(self):
        with self.assertRaises(InvalidPurchaseOrderAmount):
            self._create("Paper", 0)
        with self.assertRaises(InvalidPurchaseOrderAmount):
            self._create("Paper", -5)
        with self.assertRaises(InvalidPurchaseOrderAmount):
            self._create("Paper", None)
        self.assertEqual(order_status_for_amount(Decimal("9999.99")), "APPROVED")
        self.assertEqual(order_status_for_amount(Decimal("10000")), "APPROVAL_REQUIRED")

    def test_employee_identity_is_required(self):
        with self.assertRaises(EmployeeIdentityRequired):
            create_purchase_order("Desk", 100)

    def test_transaction_rolls_back_when_approval_insert_fails(self):
        cursor = _FakeCursor(["PO-1006"], fail_on="approval_requests")
        holder = []
        token = _as_john()
        try:
            with patch(
                "app.services.agent.purchase_order_service.get_active_user",
                return_value={"user_id": "john", "full_name": "John", "role": "EMPLOYEE"},
            ), patch(
                "app.services.agent.purchase_order_service.get_connection",
                _connection_patch(cursor, holder),
            ):
                with self.assertRaises(RuntimeError):
                    create_purchase_order("Mainframe", 20000)
        finally:
            identity.current_user.reset(token)

        self.assertTrue(holder[0].rolled_back)
        self.assertFalse(holder[0].committed)


class CreatePurchaseOrderToolTests(unittest.TestCase):
    def test_tool_name_is_create_purchase_order(self):
        self.assertEqual(create_purchase_order_tool.name, "create_purchase_order")

    @patch(
        "app.tools.purchase_order_tools.create_purchase_order_with_approval",
        new_callable=AsyncMock,
        return_value={
            "order_id": "PO-1006",
            "description": "Chairs",
            "amount": 2500.0,
            "status": "APPROVED",
            "auto_approval_eligible": True,
            "approval_path": "automatic",
            "employee_user_id": "john",
        },
    )
    def test_tool_reports_success_without_user_id_argument(self, mock_create):
        payload = json.loads(
            asyncio.run(
                create_purchase_order_tool.ainvoke(
                    {"description": "Chairs", "amount": 2500}
                )
            )
        )
        self.assertTrue(payload["success"])
        self.assertEqual(payload["order"]["order_id"], "PO-1006")
        mock_create.assert_awaited_once_with("Chairs", 2500)

    @patch(
        "app.tools.purchase_order_tools.create_purchase_order_with_approval",
        new_callable=AsyncMock,
        side_effect=InvalidPurchaseOrderAmount(0),
    )
    def test_tool_rejects_invalid_amount(self, _create):
        payload = json.loads(
            asyncio.run(
                create_purchase_order_tool.ainvoke(
                    {"description": "Chairs", "amount": 0}
                )
            )
        )
        self.assertFalse(payload["success"])
        self.assertEqual(payload["error_code"], "INVALID_INPUT")


if __name__ == "__main__":
    unittest.main()
