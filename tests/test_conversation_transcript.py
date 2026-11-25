import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage

from app.persistence import conversation_transcript as transcript


class CanonicalThreadIdTests(unittest.TestCase):
    def test_strips_agent_prefixes_only(self):
        self.assertEqual(transcript.canonical_thread_id("abc-123"), "abc-123")
        self.assertEqual(transcript.canonical_thread_id("rag-agent:abc-123"), "abc-123")
        self.assertEqual(transcript.canonical_thread_id("po-agent:abc-123"), "abc-123")
        self.assertEqual(
            transcript.canonical_thread_id("po-approval:appr-1"),
            "po-approval:appr-1",
        )


class TranscriptStoreTests(unittest.TestCase):
    def test_append_turn_writes_question_and_answer_only(self):
        table = MagicMock()
        with patch.object(transcript, "conversations_table", table):
            transcript.append_turn("rag-agent:t-1", "What is coverage?", "$500,000", source="rag")
        item = table.put_item.call_args.kwargs["Item"]
        self.assertEqual(item["PK"], "TRANSCRIPT#t-1")
        self.assertTrue(item["SK"].startswith("TURN#"))
        self.assertEqual(item["question"], "What is coverage?")
        self.assertEqual(item["answer"], "$500,000")
        self.assertEqual(item["source"], "rag")
        self.assertNotIn("rrf_candidates", item)
        self.assertNotIn("messages", item)

    def test_append_skips_empty_turns(self):
        table = MagicMock()
        with patch.object(transcript, "conversations_table", table):
            transcript.append_turn("t-1", "", "hi")
            transcript.append_turn("t-1", "hi", "")
        table.put_item.assert_not_called()

    def test_list_visible_messages_expands_turns(self):
        table = MagicMock()
        table.query.return_value = {
            "Items": [
                {"question": "Q1", "answer": "A1", "SK": "TURN#1"},
                {"question": "Q2", "answer": "A2", "SK": "TURN#2"},
            ]
        }
        with patch.object(transcript, "conversations_table", table):
            messages = transcript.list_visible_messages("t-1")
        self.assertEqual(
            messages,
            [
                {"role": "user", "text": "Q1"},
                {"role": "assistant", "text": "A1"},
                {"role": "user", "text": "Q2"},
                {"role": "assistant", "text": "A2"},
            ],
        )

    def test_recent_visible_text_is_oldest_first_tail(self):
        table = MagicMock()
        table.query.return_value = {
            "Items": [
                {"question": "one", "answer": "1"},
                {"question": "two", "answer": "2"},
            ]
        }
        with patch.object(transcript, "conversations_table", table):
            lines = transcript.recent_visible_text("t-1", limit=2)
        self.assertEqual(lines, ["user: two", "assistant: 2"])

    def test_prior_visible_skips_messages_already_in_graph(self):
        table = MagicMock()
        table.query.return_value = {
            "Items": [
                {"question": "coverage?", "answer": "$500k"},
                {"question": "add 2 and 3", "answer": "5"},
            ]
        }
        graph_messages = [
            HumanMessage(content="add 2 and 3"),
            AIMessage(content="5"),
        ]
        with patch.object(transcript, "conversations_table", table):
            extra = transcript.prior_visible_langchain_messages("t-1", graph_messages)
        self.assertEqual(len(extra), 2)
        self.assertEqual(extra[0].content, "coverage?")
        self.assertEqual(extra[1].content, "$500k")

    def test_delete_transcript_batches_items(self):
        table = MagicMock()
        table.query.return_value = {
            "Items": [
                {"PK": "TRANSCRIPT#t-1", "SK": "TURN#1"},
                {"PK": "TRANSCRIPT#t-1", "SK": "TURN#2"},
            ]
        }
        batch = MagicMock()
        table.batch_writer.return_value.__enter__.return_value = batch
        with patch.object(transcript, "conversations_table", table):
            transcript.delete_transcript("t-1")
        self.assertEqual(batch.delete_item.call_count, 2)


if __name__ == "__main__":
    unittest.main()
