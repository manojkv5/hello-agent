import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.ui.checkpoint_inspection_service import (
    REDACTED,
    list_checkpoint_snapshots,
    serialize_snapshot,
)


class FakeMessage:
    def __init__(self, content, kind="human", name=None, tool_calls=None):
        self.content = content
        self.type = kind
        self.name = name
        self.tool_calls = tool_calls


def _snapshot(**overrides):
    data = {
        "config": {"configurable": {"thread_id": "conv-1", "checkpoint_id": "cp-2"}},
        "created_at": "2026-01-02T00:00:00+00:00",
        "values": {
            "messages": [FakeMessage("hello")],
            "openai_api_key": "sk-secret",
        },
        "metadata": {"step": 3, "source": "loop"},
        "next": ("tools",),
        "tasks": [
            SimpleNamespace(
                id="task-1",
                name="wait_for_decision",
                error=None,
                interrupts=[SimpleNamespace(id="int-1", value={"action": "approve"})],
                result=None,
            )
        ],
        "interrupts": [SimpleNamespace(id="int-1", value={"action": "approve"})],
        "parent_config": {"configurable": {"checkpoint_id": "cp-1"}},
    }
    data.update(overrides)
    return SimpleNamespace(**data)


class SerializeSnapshotTests(unittest.TestCase):
    def test_serializes_history_fields_and_redacts_secrets(self):
        payload = serialize_snapshot(_snapshot())
        self.assertEqual(payload["checkpoint_id"], "cp-2")
        self.assertEqual(payload["timestamp"], "2026-01-02T00:00:00+00:00")
        self.assertEqual(payload["next"], ["tools"])
        self.assertEqual(payload["message_count"], 1)
        self.assertEqual(payload["values"]["messages"][0]["text"], "hello")
        self.assertEqual(payload["values"]["openai_api_key"], REDACTED)
        self.assertEqual(payload["metadata"]["step"], 3)
        self.assertEqual(payload["tasks"][0]["name"], "wait_for_decision")
        self.assertEqual(payload["tasks"][0]["interrupts"][0]["id"], "int-1")
        self.assertEqual(
            payload["parent_config"]["configurable"]["checkpoint_id"], "cp-1"
        )

    def test_missing_fields_are_safe(self):
        payload = serialize_snapshot(SimpleNamespace())
        self.assertIsNone(payload["checkpoint_id"])
        self.assertEqual(payload["values"], {})
        self.assertEqual(payload["next"], [])
        self.assertEqual(payload["tasks"], [])
        self.assertIsNone(payload["parent_config"])


class ListCheckpointSnapshotsTests(unittest.TestCase):
    @patch("app.services.ui.checkpoint_inspection_service.chat_agent._require_graph")
    def test_uses_chat_graph_state_history(self, mock_graph):
        graph = MagicMock()
        graph.get_state_history.return_value = [_snapshot()]
        mock_graph.return_value = graph
        rows = list_checkpoint_snapshots("conv-1", "chat")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["checkpoint_id"], "cp-2")
        graph.get_state_history.assert_called_once()
        config = graph.get_state_history.call_args.args[0]
        self.assertEqual(config["configurable"]["thread_id"], "conv-1")

    @patch(
        "app.services.ui.checkpoint_inspection_service.purchase_order_agent._require_graph"
    )
    def test_uses_purchase_order_graph(self, mock_graph):
        graph = MagicMock()
        graph.get_state_history.return_value = []
        mock_graph.return_value = graph
        self.assertEqual(list_checkpoint_snapshots("po-agent:conv-1", "purchase_order"), [])
        mock_graph.assert_called_once()

    @patch(
        "app.services.ui.checkpoint_inspection_service.approval_workflow._require_graph"
    )
    def test_uses_approval_workflow_graph(self, mock_graph):
        graph = MagicMock()
        graph.get_state_history.return_value = [_snapshot(next=("wait_for_decision",))]
        mock_graph.return_value = graph
        rows = list_checkpoint_snapshots("po-approval:appr-1", "approval")
        self.assertEqual(rows[0]["next"], ["wait_for_decision"])

    @patch("app.services.ui.checkpoint_inspection_service.chat_agent._require_graph")
    def test_missing_history_returns_empty_list(self, mock_graph):
        mock_graph.side_effect = RuntimeError("not initialized")
        self.assertEqual(list_checkpoint_snapshots("conv-1", "chat"), [])


if __name__ == "__main__":
    unittest.main()
