import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = PROJECT_ROOT / "mcp_server" / "math_server.py"


def print_tool_result(label: str, result) -> None:
    """Print text returned by an MCP tool, including error payloads."""
    texts = [
        item.text
        for item in result.content
        if isinstance(item, TextContent)
    ]
    body = "\n".join(texts) if texts else str(result)
    if result.isError:
        print(f"{label} error: {body}")
    else:
        print(f"{label}: {body}")
        if result.structuredContent is not None:
            print(f"{label} structured: {result.structuredContent}")


async def run() -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Available MCP tools:")
            for tool in tools.tools:
                print(f"- {tool.name}")
                if tool.description:
                    print(f"  {tool.description.strip()}")

            subtract_result = await session.call_tool(
                "subtract",
                arguments={"a": 20, "b": 5},
            )
            print_tool_result("subtract(20, 5)", subtract_result)

            divide_result = await session.call_tool(
                "divide",
                arguments={"a": 20, "b": 5},
            )
            print_tool_result("divide(20, 5)", divide_result)

            divide_by_zero = await session.call_tool(
                "divide",
                arguments={"a": 20, "b": 0},
            )
            print_tool_result("divide(20, 0)", divide_by_zero)


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
