import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk

from app.api import agent_api
from app.agents import chat_agent
from app.security.tool_permissions import empty_profile
from app.services.service import stream_chat_turn

JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
THREAD = "thread-chat-stream-1"


def _sse_events(body: str) -> list[dict]:
    events = []
    for frame in body.split("\n\n"):
        for line in frame.split("\n"):
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


class ChatAgentStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_ask_emits_visible_text_and_skips_tool_calls(self):
        class Graph:
            async def astream(self, payload, config, stream_mode="messages"):
                self.payload = payload
                self.config = config
                self.stream_mode = stream_mode
                yield (
                    AIMessageChunk(
                        content="",
                        tool_calls=[
                            {
                                "name": "add",
                                "args": {"a": 2, "b": 3},
                                "id": "call-1",
                            }
                        ],
                    ),
                    {"langgraph_node": "chatbot"},
                )
                yield (
                    AIMessageChunk(content="The sum is 5."),
                    {"langgraph_node": "chatbot"},
                )

            def get_state(self, config):
                return SimpleNamespace(
                    values={
                        "messages": [
                            AIMessage(content="The sum is 5."),
                        ]
                    }
                )

        graph = Graph()
        with patch.object(chat_agent, "require_owned_thread"), patch.object(
            chat_agent, "resolve_permission_profile", return_value=empty_profile()
        ), patch.object(chat_agent, "_require_graph", return_value=graph), patch.object(
            chat_agent, "append_turn"
        ) as mock_append:
            chunks = [
                text async for text in chat_agent.stream_ask("Add 2 and 3", THREAD)
            ]
        self.assertEqual(graph.stream_mode, "messages")
        self.assertEqual(graph.config["configurable"]["thread_id"], THREAD)
        self.assertEqual(chunks, ["The sum is 5."])
        mock_append.assert_called_once_with(
            THREAD, "Add 2 and 3", "The sum is 5.", source="chat"
        )

    async def test_stream_ask_normal_chat_tokens(self):
        class Graph:
            async def astream(self, payload, config, stream_mode="messages"):
                yield AIMessageChunk(content="Hello "), {}
                yield AIMessageChunk(content="there."), {}

            def get_state(self, config):
                return SimpleNamespace(
                    values={"messages": [AIMessage(content="Hello there.")]}
                )

        with patch.object(chat_agent, "require_owned_thread"), patch.object(
            chat_agent, "resolve_permission_profile", return_value=empty_profile()
        ), patch.object(chat_agent, "_require_graph", return_value=Graph()), patch.object(
            chat_agent, "append_turn"
        ):
            chunks = [text async for text in chat_agent.stream_ask("Hi", THREAD)]
        self.assertEqual(chunks, ["Hello ", "there."])

    async def test_stream_ask_drops_sql_emitted_before_profile_tool_call(self):
        profile = (
            "Account profile:\n"
            "- user_id: mary\n"
            "- email: mary@example.com\n"
            "- ssn: returned-for-approver\n"
        )

        class Graph:
            async def astream(self, payload, config, stream_mode="messages"):
                yield (
                    AIMessageChunk(content="```sql\n"),
                    {"langgraph_node": "chatbot"},
                )
                yield (
                    AIMessageChunk(
                        content="SELECT user_id, email, ssn FROM public.users"
                    ),
                    {"langgraph_node": "chatbot"},
                )
                yield (
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": "query_user_profile",
                                "args": '{"question":"show my profile data"}',
                                "id": "call-1",
                                "index": 0,
                            }
                        ],
                    ),
                    {"langgraph_node": "chatbot"},
                )
                yield (
                    AIMessage(content=profile),
                    {"langgraph_node": "chatbot"},
                )

            def get_state(self, config):
                return SimpleNamespace(
                    values={"messages": [AIMessage(content=profile)]}
                )

        with patch.object(chat_agent, "require_owned_thread"), patch.object(
            chat_agent, "resolve_permission_profile", return_value=empty_profile()
        ), patch.object(chat_agent, "_require_graph", return_value=Graph()), patch.object(
            chat_agent, "append_turn"
        ) as mock_append:
            chunks = [
                text
                async for text in chat_agent.stream_ask(
                    "show my profile data", THREAD
                )
            ]
        visible = "".join(chunks)
        self.assertIn("Account profile:", visible)
        self.assertIn("ssn: returned-for-approver", visible)
        self.assertNotIn("SELECT", visible)
        self.assertNotIn("```", visible)
        self.assertNotIn("public.users", visible)
        mock_append.assert_called_once()
        self.assertNotIn("SELECT", mock_append.call_args.args[2])

    async def test_stream_ask_john_profile_has_no_ssn_or_sql(self):
        profile = (
            "Account profile:\n"
            "- user_id: john\n"
            "- email: john@example.com\n"
        )

        class Graph:
            async def astream(self, payload, config, stream_mode="messages"):
                yield AIMessageChunk(
                    content="SELECT ssn FROM public.users WHERE user_id = %s"
                ), {}
                yield AIMessageChunk(
                    content="",
                    tool_calls=[
                        {
                            "name": "query_user_profile",
                            "args": {"question": "show my profile data"},
                            "id": "call-1",
                        }
                    ],
                ), {}
                yield AIMessage(content=profile), {}

            def get_state(self, config):
                return SimpleNamespace(
                    values={"messages": [AIMessage(content=profile)]}
                )

        with patch.object(chat_agent, "require_owned_thread"), patch.object(
            chat_agent, "resolve_permission_profile", return_value=empty_profile()
        ), patch.object(chat_agent, "_require_graph", return_value=Graph()), patch.object(
            chat_agent, "append_turn"
        ):
            visible = "".join(
                [
                    text
                    async for text in chat_agent.stream_ask(
                        "show my profile data", THREAD
                    )
                ]
            )
        self.assertIn("user_id: john", visible)
        self.assertNotIn("ssn", visible.casefold())
        self.assertNotIn("SELECT", visible)
        self.assertNotIn("%s", visible)


class StreamChatTurnTests(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_thread_id_on_tokens_and_complete(self):
        async def fake_stream(question, thread_id):
            yield "Hello "

            yield "Manoj."

        with patch("app.services.service.identity.use_user") as use_user, patch(
            "app.services.service._save_conversation_metadata"
        ), patch(
            "app.services.service.apply_explicit_memory", return_value=None
        ), patch(
            "app.services.service.purchase_order_agent.has_pending_clarification",
            return_value=False,
        ), patch(
            "app.services.service.supervisor_agent.classify",
            new=AsyncMock(return_value="chat"),
        ), patch(
            "app.services.service.chat_agent.stream_ask", new=fake_stream
        ):
            use_user.return_value.__enter__ = MagicMock(return_value=None)
            use_user.return_value.__exit__ = MagicMock(return_value=False)
            events = [
                item async for item in stream_chat_turn("Hi", THREAD, JOHN)
            ]
        self.assertEqual(events[0]["type"], "token")
        self.assertEqual(events[0]["thread_id"], THREAD)
        self.assertEqual(events[1]["text"], "Manoj.")
        self.assertEqual(events[-1], {"type": "complete", "thread_id": THREAD})

    async def test_error_event_on_failure(self):
        with patch("app.services.service.identity.use_user") as use_user, patch(
            "app.services.service._save_conversation_metadata"
        ), patch(
            "app.services.service.apply_explicit_memory",
            side_effect=RuntimeError("secret"),
        ):
            use_user.return_value.__enter__ = MagicMock(return_value=None)
            use_user.return_value.__exit__ = MagicMock(return_value=False)
            events = [
                item async for item in stream_chat_turn("Hi", THREAD, JOHN)
            ]
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["thread_id"], THREAD)
        self.assertNotIn("secret", events[-1]["message"])


class ChatStreamApiTests(unittest.TestCase):
    def test_sse_text_completion_and_nonstream_chat_still_works(self):
        app = FastAPI()
        app.include_router(agent_api.router)

        async def fake_stream(question, thread_id, user):
            yield {"type": "token", "text": "Hi ", "thread_id": thread_id}
            yield {"type": "token", "text": "there.", "thread_id": thread_id}
            yield {"type": "complete", "thread_id": thread_id}

        with patch.object(agent_api, "get_active_user", return_value=JOHN), patch.object(
            agent_api, "stream_chat_turn", new=fake_stream
        ), patch.object(
            agent_api,
            "ask_agent",
            new=AsyncMock(return_value={"answer": "legacy", "cache_hit": False}),
        ):
            client = TestClient(app)
            streamed = client.post(
                "/chat/stream",
                json={
                    "question": "hi",
                    "thread_id": THREAD,
                    "user_id": "john",
                },
            )
            self.assertEqual(streamed.status_code, 200)
            self.assertIn("text/event-stream", streamed.headers["content-type"])
            events = _sse_events(streamed.text)
            self.assertEqual(events[0]["text"], "Hi ")
            self.assertEqual(events[1]["text"], "there.")
            self.assertEqual(events[-1]["type"], "complete")
            self.assertEqual(events[-1]["thread_id"], THREAD)

            regular = client.post(
                "/chat",
                json={"question": "hi", "thread_id": THREAD, "user_id": "john"},
            )
            self.assertEqual(regular.status_code, 200)
            self.assertEqual(regular.json()["answer"], "legacy")


if __name__ == "__main__":
    unittest.main()
