import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents import rag_agent
from app.agents.document_retrieval import (
    CONVERSATION_CONTEXT_HINT,
    DOCUMENT_ANSWER_HINT,
    build_document_answer_messages,
    retrieve_document_bundle,
    retrieve_document_messages,
)
from app.agents.document_question import is_document_question


class MandatoryRetrievalTests(unittest.TestCase):
    def test_retrieve_invokes_existing_tool_once(self):
        payload = json.dumps(
            {
                "success": True,
                "query": "What is my coverage?",
                "chunks": [{"source": "quote.pdf", "chunk_index": 0, "content": "x"}],
                "chunk_count": 1,
            }
        )
        with patch(
            "app.agents.document_retrieval.search_knowledge_base"
        ) as mock_tool:
            mock_tool.invoke.return_value = payload
            messages = retrieve_document_messages("What is my coverage?")
        mock_tool.invoke.assert_called_once_with({"query": "What is my coverage?"})
        self.assertEqual(messages[0].tool_calls[0]["name"], "search_knowledge_base")
        self.assertEqual(messages[1].type, "tool")
        self.assertEqual(messages[1].name, "search_knowledge_base")
        self.assertEqual(json.loads(messages[1].content)["chunks"][0]["chunk_index"], 0)
        self.assertNotIn("rrf_candidates", json.loads(messages[1].content))

    def test_answer_prompt_includes_retrieved_passages_not_prior_chat(self):
        tool_json = json.dumps(
            {
                "success": True,
                "chunks": [
                    {
                        "source": "quote.pdf",
                        "chunk_index": 1,
                        "content": "family liability protection $ 500, 000",
                    }
                ],
                "chunk_count": 1,
            }
        )
        history = [
            HumanMessage(content="earlier chat about weather"),
            AIMessage(content="It might rain tomorrow."),
            HumanMessage(content="What is my family liability coverage limit?"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge_base",
                        "args": {"query": "What is my family liability coverage limit?"},
                        "id": "mandatory-search-knowledge-base",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(
                content=tool_json,
                name="search_knowledge_base",
                tool_call_id="mandatory-search-knowledge-base",
            ),
        ]
        prompt = build_document_answer_messages(history)
        self.assertIs(prompt[0], DOCUMENT_ANSWER_HINT)
        self.assertEqual(prompt[1].content, "What is my family liability coverage limit?")
        self.assertIn("family liability protection $ 500, 000", prompt[-1].content)
        joined = " ".join(str(getattr(item, "content", "")) for item in prompt)
        self.assertNotIn("It might rain tomorrow.", joined)
        self.assertIn("Do not invent coverage", DOCUMENT_ANSWER_HINT.content)

    def test_prior_conversation_is_labeled_and_not_tool_evidence(self):
        tool_json = json.dumps(
            {
                "success": True,
                "chunks": [{"source": "quote.pdf", "chunk_index": 1, "content": "limit 500000"}],
                "chunk_count": 1,
            }
        )
        history = [
            HumanMessage(content="What is my family liability coverage limit?"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge_base",
                        "args": {"query": "What is my family liability coverage limit?"},
                        "id": "mandatory-search-knowledge-base",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(
                content=tool_json,
                name="search_knowledge_base",
                tool_call_id="mandatory-search-knowledge-base",
            ),
        ]
        prompt = build_document_answer_messages(
            history,
            conversation_context="user: add 2 and 3\nassistant: 5",
        )
        self.assertIs(prompt[0], DOCUMENT_ANSWER_HINT)
        self.assertIs(prompt[1], CONVERSATION_CONTEXT_HINT)
        self.assertIn("Prior conversation:", prompt[2].content)
        self.assertIn("add 2 and 3", prompt[2].content)
        self.assertEqual(prompt[3].content, "What is my family liability coverage limit?")
        tool_payload = json.loads(prompt[-1].content)
        self.assertEqual(tool_payload["chunks"][0]["content"], "limit 500000")
        self.assertNotIn("rrf_candidates", tool_payload)

    def test_empty_retrieval_prompt_forbids_invented_values(self):
        tool_json = json.dumps(
            {
                "success": True,
                "chunks": [],
                "chunk_count": 0,
                "message": "The knowledge base is empty. No matching passages were found.",
            }
        )
        prompt = build_document_answer_messages(
            [
                HumanMessage(content="What is my collision coverage?"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": "What is my collision coverage?"},
                            "id": "mandatory-search-knowledge-base",
                        }
                    ],
                ),
                ToolMessage(
                    content=tool_json,
                    name="search_knowledge_base",
                    tool_call_id="mandatory-search-knowledge-base",
                ),
            ]
        )
        self.assertIn("do not provide enough information", DOCUMENT_ANSWER_HINT.content.lower())
        self.assertIn('"chunk_count": 0', prompt[-1].content)

    def test_failed_retrieval_returns_json_tool_message(self):
        with patch(
            "app.agents.document_retrieval.search_knowledge_base"
        ) as mock_tool:
            mock_tool.invoke.side_effect = RuntimeError("vector store down")
            messages = retrieve_document_messages("What is my premium?")
        payload = json.loads(messages[1].content)
        self.assertFalse(payload["success"])
        self.assertEqual(payload["chunks"], [])
        self.assertEqual(payload["error_code"], "SEARCH_ERROR")

    def test_rag_payload_from_turn_reads_mandatory_tool_message(self):
        tool_json = json.dumps(
            {
                "success": True,
                "query": "What is my coverage?",
                "chunks": [
                    {
                        "source": "quote.pdf",
                        "chunk_index": 0,
                        "content": "limit $500,000",
                        "metadata": {},
                    }
                ],
                "chunk_count": 1,
            }
        )
        turn = [
            HumanMessage(content="What is my coverage?"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge_base",
                        "args": {"query": "What is my coverage?"},
                        "id": "mandatory-search-knowledge-base",
                    }
                ],
            ),
            ToolMessage(
                content=tool_json,
                name="search_knowledge_base",
                tool_call_id="mandatory-search-knowledge-base",
            ),
            AIMessage(content="Your family liability limit is $500,000."),
        ]
        payload = rag_agent._rag_payload_from_turn("What is my coverage?", turn)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["answer"], "Your family liability limit is $500,000.")
        self.assertEqual(payload["chunk_count"], 1)
        self.assertTrue(payload["success"])

    def test_answer_prompt_contains_only_final_chunks(self):
        leaked = "Family Liability Protection $ 500, 000"
        tool_json = json.dumps(
            {
                "success": True,
                "chunk_count": 1,
                "chunks": [
                    {
                        "source": "quote.pdf",
                        "chunk_index": 13,
                        "content": "family liability protection can help protect you",
                    }
                ],
                "rrf_candidates": [
                    {"source": "quote.pdf", "chunk_index": 7, "content": leaked}
                ],
                "cross_encoder_ranked": [
                    {"source": "quote.pdf", "chunk_index": 7, "content": leaked}
                ],
            }
        )
        prompt = build_document_answer_messages(
            [
                HumanMessage(content="What liability amount does my home insurance cover?"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": "q"},
                            "id": "mandatory-search-knowledge-base",
                        }
                    ],
                ),
                ToolMessage(
                    content=tool_json,
                    name="search_knowledge_base",
                    tool_call_id="mandatory-search-knowledge-base",
                ),
            ]
        )
        tool_payload = json.loads(prompt[-1].content)
        self.assertEqual([item["chunk_index"] for item in tool_payload["chunks"]], [13])
        self.assertNotIn("rrf_candidates", tool_payload)
        self.assertNotIn("cross_encoder_ranked", tool_payload)
        self.assertNotIn(leaked, prompt[-1].content)
        self.assertNotIn("500,000", prompt[-1].content)

    def test_internal_candidates_remain_available_for_recovery(self):
        leaked = "Family Liability Protection $ 500, 000"
        payload = json.dumps(
            {
                "success": True,
                "chunks": [{"source": "quote.pdf", "chunk_index": 13, "content": "name only"}],
                "chunk_count": 1,
                "rrf_candidates": [
                    {"source": "quote.pdf", "chunk_index": 13, "content": "name only"},
                    {"source": "quote.pdf", "chunk_index": 7, "content": leaked},
                ],
                "cross_encoder_ranked": [
                    {"source": "quote.pdf", "chunk_index": 13, "content": "name only"},
                    {"source": "quote.pdf", "chunk_index": 7, "content": leaked},
                ],
            }
        )
        with patch(
            "app.agents.document_retrieval.search_knowledge_base"
        ) as mock_tool:
            mock_tool.invoke.return_value = payload
            bundle = retrieve_document_bundle("What is my coverage?")
        tool_payload = json.loads(bundle["messages"][1].content)
        self.assertNotIn("rrf_candidates", tool_payload)
        self.assertEqual(tool_payload["chunks"][0]["chunk_index"], 13)
        self.assertEqual(bundle["rrf_candidates"][1]["chunk_index"], 7)
        self.assertEqual(bundle["cross_encoder_ranked"][1]["chunk_index"], 7)
        self.assertIn("500", bundle["cross_encoder_ranked"][1]["content"])


class RagAgentAskRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_cache_hit_skips_graph_and_retrieval(self):
        graph = MagicMock()
        with patch.object(rag_agent, "_require_graph", return_value=graph), patch(
            "app.agents.rag_agent.get_cached_response",
            return_value={"answer": "Cached coverage is $500,000.", "chunks": [], "chunk_count": 0},
        ), patch(
            "app.agents.document_retrieval.search_knowledge_base"
        ) as mock_tool, patch(
            "app.agents.rag_agent.append_turn"
        ):
            result = await rag_agent.ask("What is my family liability coverage limit?", "t-cache")
        self.assertEqual(result["answer"], "Cached coverage is $500,000.")
        self.assertTrue(result["cache_hit"])
        graph.ainvoke.assert_not_called()
        mock_tool.invoke.assert_not_called()
        graph.update_state.assert_called_once()

    async def test_document_question_stores_semantic_cache_payload(self):
        graph = MagicMock()
        graph.get_state.return_value.values = {"messages": []}
        tool_json = json.dumps(
            {
                "success": True,
                "query": "What is my coverage?",
                "chunks": [
                    {
                        "source": "quote.pdf",
                        "chunk_index": 0,
                        "content": "limit $500,000",
                        "metadata": {},
                    }
                ],
                "chunk_count": 1,
            }
        )
        graph.ainvoke = AsyncMock(
            return_value={
                "messages": [
                    HumanMessage(content="What is my coverage?"),
                    ToolMessage(
                        content=tool_json,
                        name="search_knowledge_base",
                        tool_call_id="mandatory-search-knowledge-base",
                    ),
                    AIMessage(content="Your coverage limit is $500,000."),
                ],
                "judge_validated": True,
                "judge_decision": "PASS",
            }
        )
        with patch.object(rag_agent, "_require_graph", return_value=graph), patch(
            "app.agents.rag_agent.get_cached_response",
            return_value=None,
        ), patch(
            "app.agents.rag_agent.store_cached_response"
        ) as mock_store, patch(
            "app.agents.rag_agent.append_turn"
        ):
            result = await rag_agent.ask("What is my coverage?", "t-store")
        self.assertFalse(result["cache_hit"])
        mock_store.assert_called_once()
        stored_question, stored_payload = mock_store.call_args.args
        self.assertEqual(stored_question, "What is my coverage?")
        self.assertEqual(stored_payload["answer"], "Your coverage limit is $500,000.")
        self.assertEqual(stored_payload["chunk_count"], 1)

    def test_general_questions_are_not_document_questions(self):
        self.assertFalse(is_document_question("What is 12 multiplied by 8?"))

    def test_insurance_questions_are_document_questions(self):
        self.assertTrue(
            is_document_question("What is my family liability coverage limit?")
        )


if __name__ == "__main__":
    unittest.main()
