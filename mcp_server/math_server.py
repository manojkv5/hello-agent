from mcp.server.fastmcp import FastMCP

mcp = FastMCP("math-server")


@mcp.tool()
def subtract(a: float, b: float) -> float:
    """Subtract one number from another and return the difference.

    Computes a - b. Use this when the user asks to subtract, find a
    difference, or take one number away from another.
    """
    return a - b


@mcp.tool()
def divide(a: float, b: float) -> float:
    """Divide one number by another and return the quotient.

    Computes a / b. Use this when the user asks to divide or find a ratio.
    Raises an error if b is zero, because division by zero is undefined.
    """
    if b == 0:
        raise ValueError("Cannot divide by zero. Provide a non-zero value for b.")
    return a / b


def main() -> None:
    """Launch the math MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
