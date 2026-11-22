import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tools.math_tools import add, multiply

load_dotenv()

llm = ChatOpenAI(model="gpt-4.1-mini")
llm_with_tools = llm.bind_tools([multiply, add])

response = llm_with_tools.invoke(
    "Divide 20 by 2"
)

# TRACE ONLY: show which tools the LLM requested (not used by the agent).
print(f"LLM requested {len(response.tool_calls)} tool call(s): {response.tool_calls}")

tool_by_name = {
    multiply.name: multiply,
    add.name: add,
}

for call in response.tool_calls:
    result = tool_by_name[call["name"]].invoke(call["args"])
    print(call["name"], call["args"], "->", result)  # TRACE ONLY
