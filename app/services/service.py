from datetime import datetime, timezone

import boto3
from boto3.dynamodb.conditions import Key
from app import identity
from app.agents import chat_agent, purchase_order_agent, rag_agent, supervisor_agent
from app.memory.memory_service import apply_explicit_memory
from app.persistence.conversation_transcript import append_turn, list_visible_messages
from app.workflows import approval_workflow

TITLE_MAX_LENGTH = 60
USER_ID = "local-user"  # Legacy DynamoDB PK only; new writes use the request user.
CONVERSATIONS_TABLE = "hello-agent-conversations"
AWS_REGION = "us-east-1"

dynamodb = boto3.resource("dynamodb", region_name=AWS_REGION)
conversations_table = dynamodb.Table(CONVERSATIONS_TABLE)


class ConversationNotFound(Exception):
    """Raised when a thread_id is not in the conversation registry."""


class ConversationDeleteError(Exception):
    """Raised when DynamoDB conversation or checkpoint deletion fails."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _registry_user_id() -> str:
    return identity.get_current_user()["user_id"]


def _user_pk(user_id: str | None = None) -> str:
    return f"USER#{user_id or _registry_user_id()}"


def _conversation_sk(thread_id: str) -> str:
    return f"CONV#{thread_id}"


def _title_from_question(question: str) -> str:
    text = " ".join(question.split())
    if not text:
        return "New chat"
    if len(text) <= TITLE_MAX_LENGTH:
        return text
    return text[: TITLE_MAX_LENGTH - 1].rstrip() + "…"


def _item_to_conversation(item: dict) -> dict:
    return {
        "thread_id": item["thread_id"],
        "title": item["title"],
        "last_activity": item["last_activity"],
    }


def _get_conversation_item(thread_id: str) -> dict | None:
    response = conversations_table.get_item(
        Key={"PK": _user_pk(), "SK": _conversation_sk(thread_id)}
    )
    return response.get("Item")


def _save_conversation_metadata(question: str, thread_id: str) -> None:
    user_id = _registry_user_id()
    conversations_table.update_item(
        Key={"PK": _user_pk(user_id), "SK": _conversation_sk(thread_id)},
        UpdateExpression=(
            "SET last_activity = :last_activity, "
            "thread_id = if_not_exists(thread_id, :thread_id), "
            "title = if_not_exists(title, :title), "
            "user_id = if_not_exists(user_id, :user_id)"
        ),
        ExpressionAttributeValues={
            ":last_activity": _utc_now(),
            ":thread_id": thread_id,
            ":title": _title_from_question(question),
            ":user_id": user_id,
        },
    )


def _message_to_chat_item(message) -> dict:
    role_by_type = {
        "human": "user",
        "ai": "assistant",
        "system": "system",
        "tool": "tool",
    }
    role = role_by_type.get(getattr(message, "type", ""), "assistant")
    content = getattr(message, "content", "")
    if isinstance(content, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    else:
        text = str(content)
    return {"role": role, "text": text}


async def initialize() -> None:
    await chat_agent.initialize()
    await rag_agent.initialize()
    await purchase_order_agent.initialize()
    await supervisor_agent.initialize()
    await approval_workflow.initialize()


async def ask_agent(question: str, thread_id: str, user: dict) -> str:
    with identity.use_user(user):
        _save_conversation_metadata(question, thread_id)
        memory_reply = apply_explicit_memory(question)
        if memory_reply:
            append_turn(thread_id, question, memory_reply, source="memory")
            return {"answer": memory_reply, "cache_hit": False}
        return await supervisor_agent.ask(question, thread_id)


def list_conversations() -> list[dict]:
    items: list[dict] = []
    query_kwargs = {
        "KeyConditionExpression": Key("PK").eq(_user_pk()),
    }

    while True:
        response = conversations_table.query(**query_kwargs)
        items.extend(response.get("Items", []))
        last_key = response.get("LastEvaluatedKey")
        if not last_key:
            break
        query_kwargs["ExclusiveStartKey"] = last_key

    conversations = [_item_to_conversation(item) for item in items]
    return sorted(
        conversations,
        key=lambda item: item["last_activity"],
        reverse=True,
    )


def get_conversation_messages(thread_id: str) -> list[dict]:
    if _get_conversation_item(thread_id) is None:
        raise ConversationNotFound(thread_id)

    transcript = list_visible_messages(thread_id)
    if transcript:
        return transcript
    messages = chat_agent.get_messages(thread_id)
    return [_message_to_chat_item(message) for message in messages]


def delete_conversation(thread_id: str) -> None:
    """Delete one conversation owned by the current user, including checkpoints."""
    from app.services.ui.conversation_deletion_service import delete_owned_conversation

    delete_owned_conversation(thread_id)


def delete_all_conversations() -> dict:
    """Delete eligible chats for the current user. Preserve pending-approval threads."""
    from app.services.ui.conversation_deletion_service import delete_all_chat_history

    return delete_all_chat_history()
