import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tools.math_tools import multiply

load_dotenv()

llm = ChatOpenAI(model="gpt-4.1-mini")
llm_with_tools = llm.bind_tools([multiply])

response = llm_with_tools.invoke("What is hindi")

print(response)
print(response.tool_calls)
