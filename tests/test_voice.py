import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents import chat_agent
from app.api import agent_api, voice_routes_api
from app.voice import chat_bridge, function_handlers, realtime_client, realtime_session
from app.voice.function_handlers import VoiceFunctionError
from app.voice.realtime_client import VoiceConfigurationError
from app.voice.schemas import ASK_CHAT_AGENT

JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
THREAD = "thread-voice-shared-1"


def _voice_app():
    app = FastAPI()
    app.include_router(voice_routes_api.router)
    app.include_router(agent_api.router)
    return app


class FunctionValidationTests(unittest.TestCase):
    def test_requires_question(self):
        with self.assertRaises(VoiceFunctionError):
            function_handlers.validate_ask_chat_agent(ASK_CHAT_AGENT, "{}")

    def test_rejects_other_functions(self):
        with self.assertRaises(VoiceFunctionError) as ctx:
            function_handlers.validate_ask_chat_agent(
                "retrieve_documents", '{"question": "hi"}'
            )
        self.assertIn("not allowed", str(ctx.exception))
        with self.assertRaises(VoiceFunctionError):
            function_handlers.validate_ask_chat_agent(
                "create_purchase_order", '{"question": "order laptops"}'
            )

    def test_ignores_model_supplied_thread_id(self):
        question = function_handlers.validate_ask_chat_agent(
            ASK_CHAT_AGENT,
            json.dumps({"question": "Add 2 and 3", "thread_id": "forged"}),
        )
        self.assertEqual(question, "Add 2 and 3")

    def test_rejects_invalid_json(self):
        with self.assertRaises(VoiceFunctionError):
            function_handlers.validate_ask_chat_agent(ASK_CHAT_AGENT, "{")


class ChatBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_delegates_to_chat_agent_same_thread(self):
        with patch.object(
            chat_agent,
            "ask",
            new=AsyncMock(return_value={"answer": "5", "cache_hit": False}),
        ) as mock_ask, patch(
            "app.voice.chat_bridge.record_conversation_activity"
        ), patch(
            "app.agents.rag_agent.ask", new=AsyncMock()
        ) as rag_ask, patch(
            "app.agents.purchase_order_agent.ask", new=AsyncMock()
        ) as po_ask, patch(
            "app.agents.supervisor_agent.ask", new=AsyncMock()
        ) as super_ask:
            result = await chat_bridge.ask_existing_chat_agent(
                "Add 2 and 3", THREAD, JOHN
            )
        mock_ask.assert_awaited_once_with("Add 2 and 3", THREAD)
        self.assertEqual(result["thread_id"], THREAD)
        self.assertEqual(result["answer"], "5")
        rag_ask.assert_not_called()
        po_ask.assert_not_called()
        super_ask.assert_not_called()

    async def test_math_tool_messages_flow_through_langgraph(self):
        class Graph:
            async def ainvoke(self, payload, config):
                self.config = config
                return {
                    "messages": [
                        HumanMessage(content=payload["messages"][0]["content"]),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "add",
                                    "args": {"a": 2, "b": 3},
                                    "id": "call-1",
                                }
                            ],
                        ),
                        ToolMessage(content="5", tool_call_id="call-1", name="add"),
                        AIMessage(content="The sum is 5."),
                    ]
                }

            def get_state(self, config):
                return SimpleNamespace(values={"messages": []})

        graph = Graph()
        with patch.object(chat_agent, "require_owned_thread"), patch.object(
            chat_agent, "_require_graph", return_value=graph
        ), patch.object(chat_agent, "append_turn"), patch(
            "app.voice.chat_bridge.record_conversation_activity"
        ):
            result = await chat_bridge.ask_existing_chat_agent(
                "Add 2 and 3", THREAD, JOHN
            )
        self.assertEqual(graph.config["configurable"]["thread_id"], THREAD)
        self.assertEqual(result["answer"], "The sum is 5.")

    async def test_mcp_tool_messages_flow_through_langgraph(self):
        class Graph:
            async def ainvoke(self, payload, config):
                return {
                    "messages": [
                        HumanMessage(content="Divide 8 by 2"),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "divide",
                                    "args": {"a": 8, "b": 2},
                                    "id": "call-div",
                                }
                            ],
                        ),
                        ToolMessage(
                            content="4", tool_call_id="call-div", name="divide"
                        ),
                        AIMessage(content="8 divided by 2 is 4."),
                    ]
                }

            def get_state(self, config):
                return SimpleNamespace(values={"messages": []})

        with patch.object(chat_agent, "require_owned_thread"), patch.object(
            chat_agent, "_require_graph", return_value=Graph()
        ), patch.object(chat_agent, "append_turn"), patch(
            "app.voice.chat_bridge.record_conversation_activity"
        ):
            result = await chat_bridge.ask_existing_chat_agent(
                "Divide 8 by 2", THREAD, JOHN
            )
        self.assertEqual(result["answer"], "8 divided by 2 is 4.")


class RealtimeClientTests(unittest.TestCase):
    def test_missing_api_key(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False):
            with self.assertRaises(VoiceConfigurationError):
                realtime_client.require_api_key()

    def test_create_ephemeral_secret(self):
        payload = {
            "value": "ek_test_secret",
            "expires_at": 9999999999,
            "session": {"id": "sess_1", "model": "gpt-realtime-2.1"},
        }

        class FakeResponse:
            def read(self):
                return json.dumps(payload).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-test"}, clear=False), patch(
            "app.voice.realtime_client.urllib.request.urlopen",
            return_value=FakeResponse(),
        ) as urlopen:
            result = realtime_client.create_ephemeral_client_secret({"type": "realtime"})
        self.assertEqual(result["value"], "ek_test_secret")
        request = urlopen.call_args[0][0]
        self.assertEqual(request.full_url, realtime_client.OPENAI_CLIENT_SECRETS_URL)
        self.assertIn("sk-test", request.headers["Authorization"])


class VoiceApiTests(unittest.TestCase):
    def setUp(self):
        realtime_session.clear_sessions()

    def test_session_creation_and_ask_preserves_thread(self):
        openai_payload = {
            "value": "ek_live",
            "expires_at": 9999999999,
            "session": {"id": "sess_abc", "model": "gpt-realtime-2.1"},
        }
        app = _voice_app()
        with patch.object(voice_routes_api, "get_active_user", return_value=JOHN), patch(
            "app.api.voice_routes_api.create_ephemeral_client_secret",
            return_value=openai_payload,
        ), patch(
            "app.api.voice_routes_api.ask_existing_chat_agent",
            new=AsyncMock(return_value={"answer": "hello there", "thread_id": THREAD}),
        ) as mock_ask, patch.object(
            agent_api,
            "ask_agent",
            new=AsyncMock(return_value={"answer": "text-path", "cache_hit": False}),
        ):
            client = TestClient(app)
            created = client.post(
                "/voice/session",
                json={"thread_id": THREAD, "user_id": "john"},
            )
            self.assertEqual(created.status_code, 200)
            body = created.json()
            self.assertEqual(body["client_secret"], "ek_live")
            self.assertEqual(body["thread_id"], THREAD)
            self.assertNotIn("OPENAI_API_KEY", json.dumps(body))
            self.assertFalse(str(body["client_secret"]).startswith("sk-"))

            asked = client.post(
                "/voice/ask_chat_agent",
                json={
                    "voice_session_id": body["voice_session_id"],
                    "user_id": "john",
                    "name": ASK_CHAT_AGENT,
                    "arguments": json.dumps(
                        {"question": "Hi", "thread_id": "should-be-ignored"}
                    ),
                },
            )
            self.assertEqual(asked.status_code, 200)
            self.assertEqual(asked.json()["thread_id"], THREAD)
            self.assertEqual(asked.json()["answer"], "hello there")
            mock_ask.assert_awaited_once()
            self.assertEqual(mock_ask.await_args.args[1], THREAD)

            forbidden = client.post(
                "/voice/ask_chat_agent",
                json={
                    "voice_session_id": body["voice_session_id"],
                    "user_id": "john",
                    "name": "retrieve_documents",
                    "arguments": '{"question": "policy"}',
                },
            )
            self.assertEqual(forbidden.status_code, 400)

            text = client.post(
                "/chat",
                json={"question": "hi", "thread_id": THREAD, "user_id": "john"},
            )
            self.assertEqual(text.status_code, 200)
            self.assertEqual(text.json()["answer"], "text-path")

    def test_missing_api_key_returns_503(self):
        app = _voice_app()
        with patch.object(voice_routes_api, "get_active_user", return_value=JOHN), patch(
            "app.api.voice_routes_api.create_ephemeral_client_secret",
            side_effect=VoiceConfigurationError("OPENAI_API_KEY is not configured."),
        ):
            client = TestClient(app)
            response = client.post(
                "/voice/session",
                json={"thread_id": THREAD, "user_id": "john"},
            )
        self.assertEqual(response.status_code, 503)

    def test_chat_agent_error_returns_function_error_payload(self):
        openai_payload = {
            "value": "ek_live",
            "expires_at": 9999999999,
            "session": {"id": "sess_err"},
        }
        app = _voice_app()
        with patch.object(voice_routes_api, "get_active_user", return_value=JOHN), patch(
            "app.api.voice_routes_api.create_ephemeral_client_secret",
            return_value=openai_payload,
        ), patch(
            "app.api.voice_routes_api.ask_existing_chat_agent",
            new=AsyncMock(side_effect=RuntimeError("graph down")),
        ):
            client = TestClient(app)
            created = client.post(
                "/voice/session",
                json={"thread_id": THREAD, "user_id": "john"},
            )
            asked = client.post(
                "/voice/ask_chat_agent",
                json={
                    "voice_session_id": created.json()["voice_session_id"],
                    "user_id": "john",
                    "name": ASK_CHAT_AGENT,
                    "arguments": '{"question": "Hi"}',
                },
            )
        self.assertEqual(asked.status_code, 200)
        self.assertFalse(asked.json()["ok"])
        self.assertIn("could not answer", asked.json()["error"].lower())


class VoiceDoesNotRegisterSupervisorTests(unittest.TestCase):
    def test_supervisor_destinations_unchanged(self):
        from app.agents import supervisor_agent

        self.assertEqual(supervisor_agent.CHAT, "chat")
        self.assertEqual(supervisor_agent.RAG, "rag")
        self.assertEqual(supervisor_agent.PURCHASE_ORDER, "purchase_order")
        self.assertNotIn("voice", supervisor_agent.AgentRoute.model_fields["agent"].annotation.__args__)


if __name__ == "__main__":
    unittest.main()
