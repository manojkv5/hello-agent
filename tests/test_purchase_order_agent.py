import asyncio
import json
import os
import sys
import unittest
import uuid
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import boto3
from boto3.dynamodb.conditions import Key
from dotenv import load_dotenv
from langgraph_checkpoint_aws import DynamoDBSaver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.agents import purchase_order_agent
from app.services.agent.purchase_order_service import (
    AUTO_APPROVAL_THRESHOLD,
    InvalidPurchaseOrderId,
    PurchaseOrderNotFound,
    get_purchase_order,
    is_auto_approval_eligible,
)
from app.tools.purchase_order_tools import get_purchase_order_details


def _db_configured() -> bool:
    return all(
        os.getenv(name, "").strip()
        for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    )


def _openai_configured() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


class AutoApprovalThresholdTests(unittest.TestCase):
    def test_amount_below_10000_is_automatic(self):
        self.assertTrue(is_auto_approval_eligible(Decimal("2500.00")))
        self.assertTrue(is_auto_approval_eligible(Decimal("5000.00")))
        self.assertTrue(is_auto_approval_eligible(Decimal("9999.99")))

    def test_amount_equal_to_10000_requires_human(self):
        self.assertFalse(is_auto_approval_eligible(AUTO_APPROVAL_THRESHOLD))
        self.assertFalse(is_auto_approval_eligible(Decimal("10000.00")))

    def test_amount_above_10000_requires_human(self):
        self.assertFalse(is_auto_approval_eligible(Decimal("15000.00")))
        self.assertFalse(is_auto_approval_eligible(Decimal("10000.01")))


class PurchaseOrderAgentWiringTests(unittest.TestCase):
    def test_agent_binds_lookup_and_create_tools(self):
        self.assertEqual(
            [tool.name for tool in purchase_order_agent._TOOLS],
            ["get_purchase_order_details", "create_purchase_order"],
        )
        self.assertIn("get_purchase_order_details", purchase_order_agent._TOOL_HINT.content)
        self.assertIn("create_purchase_order", purchase_order_agent._TOOL_HINT.content)
        self.assertIn("$10,000", purchase_order_agent._TOOL_HINT.content)
        self.assertNotIn("read-only", purchase_order_agent._TOOL_HINT.content.lower())

    def test_initialize_compiles_an_independent_graph(self):
        asyncio.run(purchase_order_agent.initialize())
        graph = purchase_order_agent._require_graph()
        self.assertIsNotNone(graph)
        self.assertIn("chatbot", graph.nodes)
        self.assertIn("tools", graph.nodes)

    def test_uses_shared_dynamodb_checkpointer(self):
        self.assertIsInstance(purchase_order_agent._checkpointer, DynamoDBSaver)
        self.assertEqual(
            purchase_order_agent.CHECKPOINT_TABLE, "hello-agent-checkpoints"
        )
        self.assertEqual(purchase_order_agent.CHECKPOINT_REGION, "us-east-1")
        self.assertEqual(
            purchase_order_agent.checkpoint_thread_id("abc"),
            "po-agent:abc",
        )


class PendingClarificationTests(unittest.TestCase):
    def test_ai_asking_for_description_is_pending(self):
        from langchain_core.messages import AIMessage, HumanMessage

        messages = [
            HumanMessage(content="Create a purchase order for $3,000"),
            AIMessage(content="What is the description for this purchase order?"),
        ]
        self.assertTrue(purchase_order_agent._is_awaiting_create_details(messages))

    def test_ai_asking_for_amount_is_pending(self):
        from langchain_core.messages import AIMessage, HumanMessage

        messages = [
            HumanMessage(content="Create a purchase order for laptop equipment"),
            AIMessage(content="I still need the amount before I can create it."),
        ]
        self.assertTrue(purchase_order_agent._is_awaiting_create_details(messages))

    def test_completed_create_is_not_pending(self):
        from langchain_core.messages import AIMessage, HumanMessage

        messages = [
            HumanMessage(content="Create a purchase order for $3,000"),
            AIMessage(content="What is the description for this purchase order?"),
            HumanMessage(content="Laptop equipment"),
            AIMessage(
                content="Purchase order PO-1101 was created and automatically approved."
            ),
        ]
        self.assertFalse(purchase_order_agent._is_awaiting_create_details(messages))

    def test_lookup_answer_is_not_pending(self):
        from langchain_core.messages import AIMessage, HumanMessage

        messages = [
            HumanMessage(content="What is the status of PO-1003?"),
            AIMessage(content="PO-1003 is APPROVED. The amount is $2,500."),
        ]
        self.assertFalse(purchase_order_agent._is_awaiting_create_details(messages))

    def test_has_pending_clarification_reads_po_checkpoint_thread(self):
        from langchain_core.messages import AIMessage, HumanMessage
        from types import SimpleNamespace

        graph = MagicMock()
        graph.get_state.return_value = SimpleNamespace(
            values={
                "messages": [
                    HumanMessage(content="Create a purchase order for $3,000"),
                    AIMessage(
                        content="Please provide a description for this purchase order."
                    ),
                ]
            }
        )
        with patch.object(purchase_order_agent, "_graph", graph):
            self.assertTrue(purchase_order_agent.has_pending_clarification("conv-1"))
        config = graph.get_state.call_args.args[0]
        self.assertEqual(
            config["configurable"]["thread_id"],
            "po-agent:conv-1",
        )


@unittest.skipUnless(_db_configured(), "PostgreSQL environment is not configured")
class LivePurchaseOrderLookupTests(unittest.TestCase):
    def test_lookup_po_1001(self):
        order = get_purchase_order("PO-1001")
        self.assertEqual(order["order_id"], "PO-1001")
        self.assertTrue(order["description"])
        self.assertLess(order["amount"], 10000)
        self.assertTrue(order["auto_approval_eligible"])
        self.assertEqual(order["approval_path"], "automatic")

    def test_lookup_po_1003(self):
        order = get_purchase_order("PO-1003")
        self.assertEqual(order["order_id"], "PO-1003")
        self.assertEqual(order["description"], "Software licenses")
        self.assertEqual(order["amount"], 5000.00)
        self.assertTrue(order["auto_approval_eligible"])
        self.assertEqual(order["approval_path"], "automatic")

    def test_lookup_po_1005(self):
        order = get_purchase_order("PO-1005")
        self.assertEqual(order["order_id"], "PO-1005")
        self.assertEqual(order["description"], "Enterprise software")
        self.assertEqual(order["amount"], 15000.00)
        self.assertFalse(order["auto_approval_eligible"])
        self.assertEqual(order["approval_path"], "human")

    def test_lookup_nonexistent_order(self):
        with self.assertRaises(PurchaseOrderNotFound):
            get_purchase_order("PO-9999")

    def test_blank_order_id_is_invalid(self):
        with self.assertRaises(InvalidPurchaseOrderId):
            get_purchase_order("  ")

    def test_tool_lookup_po_1001(self):
        payload = json.loads(get_purchase_order_details.invoke({"order_id": "PO-1001"}))
        self.assertTrue(payload["success"])
        self.assertEqual(payload["order"]["order_id"], "PO-1001")
        self.assertTrue(payload["order"]["auto_approval_eligible"])

    def test_tool_lookup_po_1003(self):
        payload = json.loads(get_purchase_order_details.invoke({"order_id": "PO-1003"}))
        self.assertTrue(payload["success"])
        self.assertEqual(payload["order"]["amount"], 5000.00)
        self.assertEqual(payload["order"]["approval_path"], "automatic")

    def test_tool_lookup_po_1005(self):
        payload = json.loads(get_purchase_order_details.invoke({"order_id": "PO-1005"}))
        self.assertTrue(payload["success"])
        self.assertFalse(payload["order"]["auto_approval_eligible"])
        self.assertIn("human approval", payload["message"])

    def test_tool_lookup_nonexistent_order(self):
        payload = json.loads(get_purchase_order_details.invoke({"order_id": "PO-9999"}))
        self.assertFalse(payload["success"])
        self.assertEqual(payload["error_code"], "ORDER_NOT_FOUND")


@unittest.skipUnless(
    _db_configured() and _openai_configured(),
    "PostgreSQL and OPENAI_API_KEY are required for live agent questions",
)
class LivePurchaseOrderAgentAskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = asyncio.Runner()
        cls.runner.run(purchase_order_agent.initialize())
        cls.checkpoints = boto3.resource(
            "dynamodb", region_name=purchase_order_agent.CHECKPOINT_REGION
        ).Table(purchase_order_agent.CHECKPOINT_TABLE)

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()

    def setUp(self):
        self.thread_id = f"test-{uuid.uuid4()}"

    def tearDown(self):
        purchase_order_agent.delete_thread(self.thread_id)

    def _checkpoint_items(self):
        pk = f"CHECKPOINT_{purchase_order_agent.checkpoint_thread_id(self.thread_id)}"
        return self.checkpoints.query(KeyConditionExpression=Key("PK").eq(pk))["Items"]

    def test_agent_answers_po_1001_as_automatic(self):
        answer = self.runner.run(
            purchase_order_agent.ask(
                "Look up purchase order PO-1001. What is the amount and approval path?",
                self.thread_id,
            )
        )
        lowered = answer.lower()
        self.assertTrue("2500" in answer or "2,500" in answer)
        self.assertTrue("automatic" in lowered or "auto" in lowered)

    def test_agent_retrieves_po_1003_and_writes_checkpoints(self):
        answer = self.runner.run(
            purchase_order_agent.ask(
                "Look up purchase order PO-1003. What is the amount and approval path?",
                self.thread_id,
            )
        )
        lowered = answer.lower()
        self.assertTrue("5000" in answer or "5,000" in answer)
        self.assertTrue("automatic" in lowered or "auto" in lowered)
        items = self._checkpoint_items()
        self.assertGreater(len(items), 0)
        self.assertTrue(
            all(
                item["PK"].startswith("CHECKPOINT_po-agent:")
                for item in items
            )
        )

    def test_agent_answers_po_1005_as_human(self):
        answer = self.runner.run(
            purchase_order_agent.ask(
                "Look up purchase order PO-1005. Does it need human approval?",
                self.thread_id,
            )
        )
        lowered = answer.lower()
        self.assertTrue("15000" in answer or "15,000" in answer)
        self.assertTrue("human" in lowered)


if __name__ == "__main__":
    unittest.main()
