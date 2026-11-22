from langchain.tools import tool


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the product a * b."""
    return a * b


@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum a + b."""
    return a + b

