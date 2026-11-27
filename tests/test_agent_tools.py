import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import chat_agent
from app.tools.rag_tools import search_knowledge_base


class AgentToolIntegrationTests(unittest.TestCase):
    def test_search_knowledge_base_exists_for_rag_agent(self):
        self.assertEqual(search_knowledge_base.name, "search_knowledge_base")

    def test_chat_hint_covers_math_not_retrieval(self):
        hint = chat_agent._TOOL_HINT.content
        self.assertIn("add", hint)
        self.assertIn("multiply", hint)
        self.assertIn("subtract", hint)
        self.assertIn("divide", hint)
        self.assertIn("query_user_profile", hint)
        self.assertNotIn("search_knowledge_base", hint)


if __name__ == "__main__":
    unittest.main()
