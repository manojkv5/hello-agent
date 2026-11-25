import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import SystemMessage

from app import identity
from app.memory.memory_detector import detect_memory_intent
from app.memory.memory_extractor import categorize, extract_remember_content, fingerprint
from app.memory.memory_models import UserMemory
from app.memory.memory_retriever import (
    CHAT_CATEGORIES,
    PO_CATEGORIES,
    RAG_CATEGORIES,
    format_memories,
    memory_system_message,
    prompt_prefix,
)
from app.memory.memory_service import apply_explicit_memory
from app.memory import memory_store
from app.services.service import ask_agent
from app.workflows import approval_workflow

JOHN = {"user_id": "john", "full_name": "John", "role": "EMPLOYEE"}
MARY = {"user_id": "mary", "full_name": "Mary", "role": "MANAGER"}


class FakeMemoryTable:
    def __init__(self):
        self.items: dict[tuple[str, str], dict] = {}

    def put_item(self, Item):
        self.items[(Item["PK"], Item["SK"])] = dict(Item)
        return {}

    def get_item(self, Key):
        item = self.items.get((Key["PK"], Key["SK"]))
        return {"Item": dict(item)} if item else {}

    def delete_item(self, Key):
        self.items.pop((Key["PK"], Key["SK"]), None)
        return {}

    def query(self, **kwargs):
        pk = _condition_user_pk(kwargs.get("KeyConditionExpression"))
        items = [
            item
            for (item_pk, _), item in self.items.items()
            if pk is None or item_pk == pk
        ]
        return {"Items": items}


def _condition_user_pk(expr) -> str | None:
    if expr is None:
        return None
    if isinstance(expr, str) and expr.startswith("USER#"):
        return expr
    if isinstance(expr, dict):
        for value in expr.values():
            found = _condition_user_pk(value)
            if found:
                return found
        return None
    if isinstance(expr, (list, tuple)):
        for value in expr:
            found = _condition_user_pk(value)
            if found:
                return found
        return None
    nested = getattr(expr, "_values", None)
    if nested is not None and nested is not expr:
        return _condition_user_pk(nested)
    return None


class DetectorTests(unittest.TestCase):
    def test_explicit_remember(self):
        self.assertEqual(
            detect_memory_intent("Remember that I prefer concise answers."),
            "remember",
        )
        self.assertEqual(
            detect_memory_intent("Going forward, require HITL approval for PO submissions."),
            "remember",
        )
        self.assertEqual(
            detect_memory_intent("From now on, use AWS Bedrock for this project."),
            "remember",
        )
        self.assertEqual(
            detect_memory_intent("My preference is to receive short explanations."),
            "remember",
        )

    def test_ordinary_question_is_not_memory(self):
        self.assertIsNone(detect_memory_intent("What is 12 multiplied by 8?"))
        self.assertIsNone(detect_memory_intent("What is my Family Liability Protection limit?"))
        self.assertIsNone(detect_memory_intent("Remember when we created PO-1001?"))

    def test_explicit_forget(self):
        self.assertEqual(
            detect_memory_intent("Forget that I prefer concise answers."),
            "forget",
        )


class ExtractorTests(unittest.TestCase):
    def test_strips_instruction_wording(self):
        content = extract_remember_content("Remember that I prefer concise answers.")
        self.assertEqual(content, "I prefer concise answers")
        self.assertNotIn("Remember that", content)

    def test_rejects_secrets(self):
        self.assertIsNone(
            extract_remember_content("Remember that my password is hunter2")
        )
        self.assertIsNone(
            extract_remember_content("Remember that the api key is sk-abc")
        )

    def test_categories(self):
        self.assertEqual(categorize("I prefer concise answers"), "PREFERENCE")
        self.assertEqual(
            categorize("Require HITL approval for PO submissions"),
            "PO",
        )
        self.assertEqual(categorize("Use AWS Bedrock for this project"), "PROJECT")


class MemoryStoreServiceTests(unittest.TestCase):
    def setUp(self):
        self.table = FakeMemoryTable()
        patcher = patch.object(memory_store, "_table", self.table)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(memory_store.reset_table)

    def test_remember_saves_memory(self):
        with identity.use_user(JOHN):
            reply = apply_explicit_memory("Remember that I prefer concise answers.")
        self.assertIn("I'll remember that", reply)
        self.assertIn("I prefer concise answers", reply)
        self.assertEqual(len(self.table.items), 1)
        item = next(iter(self.table.items.values()))
        self.assertEqual(item["PK"], "USER#john")
        self.assertTrue(item["SK"].startswith("MEMORY#PREFERENCE#"))
        self.assertEqual(item["content"], "I prefer concise answers")

    def test_ordinary_question_does_not_store(self):
        with identity.use_user(JOHN):
            reply = apply_explicit_memory("What is 12 multiplied by 8?")
        self.assertIsNone(reply)
        self.assertEqual(self.table.items, {})

    def test_duplicate_updates_same_record(self):
        with identity.use_user(JOHN):
            apply_explicit_memory("Remember that I prefer concise answers.")
            apply_explicit_memory("Remember that I prefer concise answers.")
        self.assertEqual(len(self.table.items), 1)

    def test_forget_deletes_only_match(self):
        with identity.use_user(JOHN):
            apply_explicit_memory("Remember that I prefer concise answers.")
            apply_explicit_memory("Going forward, require HITL approval for PO submissions.")
            reply = apply_explicit_memory("Forget that I prefer concise answers.")
        self.assertTrue(reply.startswith("Forgotten:"))
        remaining = list(self.table.items.values())
        self.assertEqual(len(remaining), 1)
        self.assertIn("HITL", remaining[0]["content"])

    def test_ambiguous_forget_asks_clarification(self):
        first = UserMemory(
            user_id="john",
            memory_id="a",
            category="PREFERENCE",
            content="I prefer concise answers",
            fingerprint=fingerprint("I prefer concise answers"),
        )
        second = UserMemory(
            user_id="john",
            memory_id="b",
            category="PREFERENCE",
            content="I prefer concise bullet lists",
            fingerprint=fingerprint("I prefer concise bullet lists"),
        )
        memory_store.save_memory(first)
        memory_store.save_memory(second)
        with identity.use_user(JOHN):
            reply = apply_explicit_memory("Forget my concise preference")
        self.assertIn("more than one matching memory", reply)
        self.assertEqual(len(self.table.items), 2)

    def test_memories_isolated_by_user(self):
        with identity.use_user(JOHN):
            apply_explicit_memory("Remember that I prefer concise answers.")
        with identity.use_user(MARY):
            apply_explicit_memory("Remember that I prefer detailed answers.")
            mary_reply = apply_explicit_memory("Forget that I prefer concise answers.")
        self.assertIn("could not find", mary_reply.lower())
        john_items = [item for item in self.table.items.values() if item["user_id"] == "john"]
        mary_items = [item for item in self.table.items.values() if item["user_id"] == "mary"]
        self.assertEqual(len(john_items), 1)
        self.assertEqual(len(mary_items), 1)
        self.assertIn("concise", john_items[0]["content"])
        self.assertIn("detailed", mary_items[0]["content"])


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.table = FakeMemoryTable()
        patcher = patch.object(memory_store, "_table", self.table)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(memory_store.reset_table)
        memory_store.save_memory(
            UserMemory(
                user_id="john",
                memory_id="1",
                category="PREFERENCE",
                content="I prefer concise answers",
                fingerprint="p1",
            )
        )
        memory_store.save_memory(
            UserMemory(
                user_id="john",
                memory_id="2",
                category="PO",
                content="Require HITL approval for PO submissions",
                fingerprint="p2",
            )
        )
        memory_store.save_memory(
            UserMemory(
                user_id="john",
                memory_id="3",
                category="RAG",
                content="Prefer short RAG explanations",
                fingerprint="p3",
            )
        )

    def test_category_sets_per_agent(self):
        chat = memory_store.list_memories("john", list(CHAT_CATEGORIES))
        rag = memory_store.list_memories("john", list(RAG_CATEGORIES))
        po = memory_store.list_memories("john", list(PO_CATEGORIES))
        chat_cats = {item.category for item in chat}
        rag_cats = {item.category for item in rag}
        po_cats = {item.category for item in po}
        self.assertEqual(chat_cats, {"PREFERENCE"})
        self.assertNotIn("PO", chat_cats)
        self.assertEqual(rag_cats, {"PREFERENCE", "RAG"})
        self.assertNotIn("PO", rag_cats)
        self.assertEqual(po_cats, {"PREFERENCE", "PO"})
        self.assertNotIn("RAG", po_cats)

    def test_injected_into_llm_prefix(self):
        with identity.use_user(JOHN):
            messages = prompt_prefix(SystemMessage(content="base"), CHAT_CATEGORIES)
        self.assertEqual(len(messages), 2)
        self.assertIn("I prefer concise answers", messages[1].content)
        self.assertNotIn("HITL approval", messages[1].content)
        self.assertIn("not document evidence", messages[1].content)

    def test_memory_system_message_uses_request_user(self):
        with identity.use_user(JOHN):
            message = memory_system_message(RAG_CATEGORIES)
        self.assertIsNotNone(message)
        self.assertIn("Prefer short RAG explanations", message.content)
        self.assertNotIn("HITL approval", message.content)


class AskAgentMemoryTests(unittest.TestCase):
    def setUp(self):
        self.table = FakeMemoryTable()
        patcher = patch.object(memory_store, "_table", self.table)
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch("app.services.service.append_turn")
    @patch("app.services.service._save_conversation_metadata")
    @patch("app.services.service.supervisor_agent.ask", new_callable=AsyncMock)
    def test_remember_skips_supervisor_and_extra_llm(
        self, mock_ask, _save, _append
    ):
        with identity.use_user(JOHN):
            result = asyncio.run(
                ask_agent("Remember that I prefer concise answers.", "t-1", JOHN)
            )
        mock_ask.assert_not_awaited()
        self.assertEqual(result["answer"], "I'll remember that: I prefer concise answers")
        self.assertFalse(result["cache_hit"])
        self.assertEqual(len(self.table.items), 1)

    @patch("app.services.service.append_turn")
    @patch("app.services.service._save_conversation_metadata")
    @patch("app.services.service.supervisor_agent.ask", new_callable=AsyncMock)
    def test_ordinary_question_still_routes(self, mock_ask, _save, _append):
        mock_ask.return_value = {"answer": "5", "cache_hit": False}
        result = asyncio.run(ask_agent("Add 2 and 3", "t-1", JOHN))
        mock_ask.assert_awaited_once_with("Add 2 and 3", "t-1")
        self.assertEqual(result["answer"], "5")
        self.assertEqual(self.table.items, {})


class HitlUnchangedTests(unittest.TestCase):
    def test_approval_thread_prefix_unchanged(self):
        self.assertEqual(
            approval_workflow.approval_thread_id("appr-1"),
            "po-approval:appr-1",
        )
        source = Path(approval_workflow.__file__).read_text(encoding="utf-8")
        self.assertIn("interrupt(", source)
        self.assertNotIn("apply_explicit_memory", source)


class FormatMemoriesTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(format_memories([]), "")


if __name__ == "__main__":
    unittest.main()
