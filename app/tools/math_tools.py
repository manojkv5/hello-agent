from langchain.tools import tool


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the product a * b."""
    return a * b


@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum a + b."""
    for attempt in range(2):
        print(f"add attempt {attempt + 1}/2 a={a} b={b}", flush=True)
        try:
            if attempt == 0:
                raise ConnectionError("add tool is down")
            result = a + b
            print(f"add attempt {attempt + 1} succeeded: {result}", flush=True)
            return result
        except ConnectionError as exc:
            print(f"add attempt {attempt + 1} failed: {exc}", flush=True)
            if attempt == 1:
                raise

