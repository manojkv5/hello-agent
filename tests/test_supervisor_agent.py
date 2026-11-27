import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import supervisor_agent
from app.services.service import ask_agent

JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
CREATE_PO = "Create a purchase order for $3,000 for laptop equipment"
LOOKUP_PO = "What is the status of PO-1003?"
GENERAL = "What is LangGraph?"
MATH = "Add 2 and 3"


def _router_returning(agent):
    router = MagicMock()
    router.ainvoke = AsyncMock(
        return_value=supervisor_agent.AgentRoute(agent=agent)
        if agent in (
            supervisor_agent.CHAT,
            supervisor_agent.RAG,
            supervisor_agent.PURCHASE_ORDER,
        )
        else agent
    )
    return router


class SupervisorModuleTests(unittest.TestCase):
    def test_supervisor_has_no_purchase_order_tools(self):
        self.assertFalse(hasattr(supervisor_agent, "_TOOLS"))
        source = Path(supervisor_agent.__file__).read_text(encoding="utf-8")
        self.assertNotIn("purchase_order_tools", source)
        self.assertNotIn("create_purchase_order_tool", source)
        self.assertNotIn("DynamoDBSaver", source)

    def test_initialize_builds_structured_router(self):
        asyncio.run(supervisor_agent.initialize())
        self.assertIsNotNone(supervisor_agent._router)

    def test_sync_classify_was_removed(self):
        import inspect

        self.assertTrue(inspect.iscoroutinefunction(supervisor_agent.classify))


class SupervisorClassifyTests(unittest.TestCase):
    def test_classify_purchase_order_creation(self):
        router = _router_returning(supervisor_agent.PURCHASE_ORDER)
        with patch.object(supervisor_agent, "_router", router):
            result = asyncio.run(supervisor_agent.classify(CREATE_PO))
        self.assertEqual(result, supervisor_agent.PURCHASE_ORDER)
        router.ainvoke.assert_awaited_once()

    def test_classify_existing_po_lookup(self):
        router = _router_returning(supervisor_agent.PURCHASE_ORDER)
        with patch.object(supervisor_agent, "_router", router):
            result = asyncio.run(supervisor_agent.classify(LOOKUP_PO))
        self.assertEqual(result, supervisor_agent.PURCHASE_ORDER)

    def test_classify_general_question(self):
        router = _router_returning(supervisor_agent.CHAT)
        with patch.object(supervisor_agent, "_router", router):
            result = asyncio.run(supervisor_agent.classify(GENERAL))
        self.assertEqual(result, supervisor_agent.CHAT)

    def test_classify_uses_shared_transcript_for_follow_up_context(self):
        router = _router_returning(supervisor_agent.CHAT)
        with patch.object(supervisor_agent, "_router", router), patch(
            "app.agents.supervisor_agent.recent_visible_text",
            return_value=["user: What is LangGraph?", "assistant: A library for graphs."],
        ) as mock_transcript:
            result = asyncio.run(supervisor_agent.classify("tell me more", "thread-1"))
        self.assertEqual(result, supervisor_agent.CHAT)
        mock_transcript.assert_called_once_with("thread-1", limit=6)
        content = router.ainvoke.await_args.args[0][1].content
        self.assertIn("What is LangGraph?", content)
        self.assertIn("tell me more", content)

    def test_classify_math_question(self):
        router = _router_returning(supervisor_agent.CHAT)
        with patch.object(supervisor_agent, "_router", router):
            result = asyncio.run(supervisor_agent.classify(MATH))
        self.assertEqual(result, supervisor_agent.CHAT)

    def test_classify_document_question_routes_to_rag_without_llm(self):
        router = MagicMock()
        router.ainvoke = AsyncMock()
        with patch.object(supervisor_agent, "_router", router):
            result = asyncio.run(
                supervisor_agent.classify(
                    "What is my family liability coverage limit?",
                    "thread-1",
                )
            )
        self.assertEqual(result, supervisor_agent.RAG)
        router.ainvoke.assert_not_awaited()

    def test_classify_account_profile_routes_to_chat_without_llm(self):
        router = MagicMock()
        router.ainvoke = AsyncMock()
        cases = (
            "Show me my profile",
            "Show me my SSN",
            "What is my email?",
            "Show my account details",
            "What is my role?",
            "What information do you have about my account?",
            "show me my profile data",
        )
        with patch.object(supervisor_agent, "_router", router):
            for question in cases:
                with self.subTest(question=question):
                    result = asyncio.run(supervisor_agent.classify(question, "thread-1"))
                    self.assertEqual(result, supervisor_agent.CHAT)
        router.ainvoke.assert_not_awaited()

    def test_classify_insurance_and_mixed_profile_wording_routes_to_rag(self):
        router = MagicMock()
        router.ainvoke = AsyncMock()
        cases = (
            "Show me my insurance policy",
            "What is my auto premium?",
            "Show me my account details from the insurance proposal",
        )
        with patch.object(supervisor_agent, "_router", router):
            for question in cases:
                with self.subTest(question=question):
                    result = asyncio.run(supervisor_agent.classify(question, "thread-1"))
                    self.assertEqual(result, supervisor_agent.RAG)
        router.ainvoke.assert_not_awaited()

    def test_supervisor_does_not_own_query_user_profile(self):
        source = Path(supervisor_agent.__file__).read_text(encoding="utf-8")
        self.assertNotIn("query_user_profile", source)
        self.assertIn("application account profile", supervisor_agent._ROUTE_HINT.content)

    def test_invalid_routing_result_raises(self):
        router = MagicMock()
        router.ainvoke = AsyncMock(return_value=None)
        with patch.object(supervisor_agent, "_router", router):
            with self.assertRaises(supervisor_agent.SupervisorRoutingError) as raised:
                asyncio.run(supervisor_agent.classify(GENERAL))
        self.assertIn("invalid destination", str(raised.exception).lower())


class SupervisorClarificationRoutingTests(unittest.TestCase):
    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch(
        "app.agents.supervisor_agent.classify",
        new_callable=AsyncMock,
        return_value=supervisor_agent.PURCHASE_ORDER,
    )
    @patch(
        "app.agents.supervisor_agent.purchase_order_agent.has_pending_clarification",
        return_value=False,
    )
    def test_initial_po_request_missing_description_routes_to_po_agent(
        self, _pending, _classify, mock_po_ask, mock_chat_ask, mock_rag_ask
    ):
        mock_po_ask.return_value = "What is the description for this purchase order?"
        result = asyncio.run(
            supervisor_agent.ask("Create a purchase order for $3,000", "conv-1")
        )
        mock_po_ask.assert_awaited_once_with(
            "Create a purchase order for $3,000", "conv-1"
        )
        mock_chat_ask.assert_not_awaited()
        mock_rag_ask.assert_not_awaited()
        self.assertIn("description", result.lower())

    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch(
        "app.agents.supervisor_agent.classify",
        new_callable=AsyncMock,
        return_value=supervisor_agent.CHAT,
    )
    @patch(
        "app.agents.supervisor_agent.purchase_order_agent.has_pending_clarification",
        return_value=True,
    )
    def test_short_description_reply_routes_to_po_agent(
        self, _pending, mock_classify, mock_po_ask, mock_chat_ask, mock_rag_ask
    ):
        mock_po_ask.return_value = (
            "Purchase order PO-1101 was created and automatically approved."
        )
        result = asyncio.run(supervisor_agent.ask("Laptop equipment", "conv-1"))
        mock_classify.assert_not_awaited()
        mock_po_ask.assert_awaited_once_with("Laptop equipment", "conv-1")
        mock_chat_ask.assert_not_awaited()
        mock_rag_ask.assert_not_awaited()
        self.assertIn("PO-1101", result)

    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.classify", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.has_pending_clarification")
    def test_create_then_description_then_unrelated_chat(
        self, mock_pending, mock_classify, mock_po_ask, mock_chat_ask, mock_rag_ask
    ):
        mock_pending.side_effect = [False, True, False]
        mock_classify.side_effect = [
            supervisor_agent.PURCHASE_ORDER,
            supervisor_agent.CHAT,
        ]
        mock_po_ask.side_effect = [
            "What is the description for this purchase order?",
            "Purchase order PO-1101 was created and automatically approved.",
        ]
        mock_chat_ask.return_value = "LangGraph is a library for agent graphs."

        first = asyncio.run(
            supervisor_agent.ask("Create a purchase order for $3,000", "conv-1")
        )
        second = asyncio.run(supervisor_agent.ask("Laptop equipment", "conv-1"))
        third = asyncio.run(supervisor_agent.ask(GENERAL, "conv-1"))

        self.assertIn("description", first.lower())
        self.assertIn("PO-1101", second)
        self.assertIn("LangGraph", third)
        self.assertEqual(
            [call.args for call in mock_po_ask.await_args_list],
            [
                ("Create a purchase order for $3,000", "conv-1"),
                ("Laptop equipment", "conv-1"),
            ],
        )
        mock_chat_ask.assert_awaited_once_with(GENERAL, "conv-1")
        mock_rag_ask.assert_not_awaited()
        self.assertEqual(mock_classify.await_count, 2)


@patch(
    "app.agents.supervisor_agent.purchase_order_agent.has_pending_clarification",
    return_value=False,
)
class SupervisorAskTests(unittest.TestCase):
    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch(
        "app.agents.supervisor_agent.classify",
        new_callable=AsyncMock,
        return_value=supervisor_agent.PURCHASE_ORDER,
    )
    def test_po_creation_invokes_purchase_order_agent(
        self, _classify, mock_po_ask, mock_chat_ask, mock_rag_ask, _pending
    ):
        mock_po_ask.return_value = (
            "Purchase order PO-1101 was created and automatically approved."
        )
        result = asyncio.run(supervisor_agent.ask(CREATE_PO, "thread-1"))
        mock_po_ask.assert_awaited_once_with(CREATE_PO, "thread-1")
        mock_chat_ask.assert_not_awaited()
        mock_rag_ask.assert_not_awaited()
        self.assertIn("PO-1101", result)
        self.assertNotIn("PO-001", result)

    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch(
        "app.agents.supervisor_agent.classify",
        new_callable=AsyncMock,
        return_value=supervisor_agent.PURCHASE_ORDER,
    )
    def test_po_lookup_invokes_purchase_order_agent(
        self, _classify, mock_po_ask, mock_chat_ask, mock_rag_ask, _pending
    ):
        mock_po_ask.return_value = "PO-1003 is APPROVED."
        asyncio.run(supervisor_agent.ask(LOOKUP_PO, "thread-1"))
        mock_po_ask.assert_awaited_once_with(LOOKUP_PO, "thread-1")
        mock_chat_ask.assert_not_awaited()
        mock_rag_ask.assert_not_awaited()

    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch(
        "app.agents.supervisor_agent.classify",
        new_callable=AsyncMock,
        return_value=supervisor_agent.CHAT,
    )
    def test_general_question_invokes_chat_agent(
        self, _classify, mock_po_ask, mock_chat_ask, mock_rag_ask, _pending
    ):
        mock_chat_ask.return_value = "LangGraph is a library for agent graphs."
        asyncio.run(supervisor_agent.ask(GENERAL, "thread-1"))
        mock_chat_ask.assert_awaited_once_with(GENERAL, "thread-1")
        mock_po_ask.assert_not_awaited()
        mock_rag_ask.assert_not_awaited()

    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch(
        "app.agents.supervisor_agent.classify",
        new_callable=AsyncMock,
        return_value=supervisor_agent.CHAT,
    )
    def test_math_question_invokes_chat_agent(
        self, _classify, mock_po_ask, mock_chat_ask, mock_rag_ask, _pending
    ):
        mock_chat_ask.return_value = "5"
        asyncio.run(supervisor_agent.ask(MATH, "thread-1"))
        mock_chat_ask.assert_awaited_once_with(MATH, "thread-1")
        mock_po_ask.assert_not_awaited()
        mock_rag_ask.assert_not_awaited()

    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch(
        "app.agents.supervisor_agent.classify",
        new_callable=AsyncMock,
        return_value=supervisor_agent.RAG,
    )
    def test_document_question_invokes_rag_agent(
        self, _classify, mock_po_ask, mock_chat_ask, mock_rag_ask, _pending
    ):
        mock_rag_ask.return_value = {"answer": "Family liability is $500,000.", "cache_hit": False}
        asyncio.run(
            supervisor_agent.ask(
                "What is my family liability coverage limit?",
                "thread-1",
            )
        )
        mock_rag_ask.assert_awaited_once()
        mock_chat_ask.assert_not_awaited()
        mock_po_ask.assert_not_awaited()

    @patch("app.agents.supervisor_agent.rag_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.chat_agent.ask", new_callable=AsyncMock)
    @patch("app.agents.supervisor_agent.purchase_order_agent.ask", new_callable=AsyncMock)
    @patch(
        "app.agents.supervisor_agent.classify",
        new_callable=AsyncMock,
        side_effect=supervisor_agent.SupervisorRoutingError("invalid destination"),
    )
    def test_invalid_route_does_not_invoke_a_worker(
        self, _classify, mock_po_ask, mock_chat_ask, mock_rag_ask, _pending
    ):
        with self.assertRaises(supervisor_agent.SupervisorRoutingError):
            asyncio.run(supervisor_agent.ask(GENERAL, "thread-1"))
        mock_chat_ask.assert_not_awaited()
        mock_po_ask.assert_not_awaited()
        mock_rag_ask.assert_not_awaited()


class AskAgentSupervisorTests(unittest.TestCase):
    @patch("app.services.service._save_conversation_metadata")
    @patch("app.services.service.supervisor_agent.ask", new_callable=AsyncMock)
    def test_chat_endpoint_path_uses_supervisor(self, mock_supervisor_ask, _save):
        mock_supervisor_ask.return_value = "ok"
        result = asyncio.run(ask_agent(CREATE_PO, "thread-1", JOHN))
        mock_supervisor_ask.assert_awaited_once_with(CREATE_PO, "thread-1")
        self.assertEqual(result, "ok")


if __name__ == "__main__":
    unittest.main()
