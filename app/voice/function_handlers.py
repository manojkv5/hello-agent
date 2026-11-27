import json

from app.voice.schemas import ASK_CHAT_AGENT, MAX_QUESTION_LENGTH

ALLOWED_FUNCTIONS = frozenset({ASK_CHAT_AGENT})


class VoiceFunctionError(ValueError):
    """Invalid Realtime function name or arguments."""


def parse_function_arguments(raw) -> dict:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise VoiceFunctionError("Function arguments must be a JSON object.")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise VoiceFunctionError("Function arguments must be valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise VoiceFunctionError("Function arguments must be a JSON object.")
    return parsed


def validate_ask_chat_agent(name: str, raw_arguments) -> str:
    if name != ASK_CHAT_AGENT:
        raise VoiceFunctionError(
            f"Function '{name}' is not allowed. Voice may only call {ASK_CHAT_AGENT}."
        )
    args = parse_function_arguments(raw_arguments)
    if "thread_id" in args or "user_id" in args:
        # Conversation identity is bound on the server session, never from the model.
        args = {key: value for key, value in args.items() if key == "question"}
    question = args.get("question")
    if not isinstance(question, str) or not question.strip():
        raise VoiceFunctionError("ask_chat_agent requires a non-empty question string.")
    question = question.strip()
    if len(question) > MAX_QUESTION_LENGTH:
        raise VoiceFunctionError("Question is too long.")
    extra = set(args) - {"question"}
    if extra:
        raise VoiceFunctionError(
            "ask_chat_agent only accepts the question argument."
        )
    return question
