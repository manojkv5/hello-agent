import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import chat_agent
from app.tools.rag_tools import search_knowledge_base


class AgentToolIntegrationTests(unittest.TestCase):
    def test_search_knowledge_base_is_imported_for_the_graph(self):
        self.assertEqual(search_knowledge_base.name, "search_knowledge_base")
        self.assertIn("search_knowledge_base", chat_agent._TOOL_HINT.content)
        self.assertIn("knowledge base", chat_agent._TOOL_HINT.content.lower())

    def test_hint_covers_math_and_retrieval(self):
        hint = chat_agent._TOOL_HINT.content
        self.assertIn("add", hint)
        self.assertIn("multiply", hint)
        self.assertIn("subtract", hint)
        self.assertIn("divide", hint)
        self.assertIn("Do not invent document facts", hint)


if __name__ == "__main__":
    unittest.main()
