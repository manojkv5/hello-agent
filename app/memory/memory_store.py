"""DynamoDB persistence for hello-agent-user-memory. Does not create tables."""

from __future__ import annotations

import logging
import os
import uuid

from dotenv import load_dotenv
import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

from app.memory.memory_models import UserMemory, utc_now

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_TABLE = "hello-agent-user-memory"
DEFAULT_REGION = "us-east-1"

_table = None


def table_name() -> str:
    return os.getenv("USER_MEMORY_TABLE", DEFAULT_TABLE).strip() or DEFAULT_TABLE


def aws_region() -> str:
    return os.getenv("AWS_REGION", DEFAULT_REGION).strip() or DEFAULT_REGION


def _table_resource():
    global _table
    if _table is None:
        dynamodb = boto3.resource("dynamodb", region_name=aws_region())
        _table = dynamodb.Table(table_name())
    return _table


def reset_table() -> None:
    """Used by tests to inject a mock table."""
    global _table
    _table = None


def save_memory(memory: UserMemory) -> UserMemory:
    item = memory.to_item()
    _table_resource().put_item(Item=item)
    return memory


def get_memory(user_id: str, category: str, memory_id: str) -> UserMemory | None:
    response = _table_resource().get_item(
        Key={"PK": f"USER#{user_id}", "SK": f"MEMORY#{category}#{memory_id}"}
    )
    item = response.get("Item")
    if not item:
        return None
    return UserMemory.from_item(item)


def list_memories(user_id: str, categories: list[str] | None = None) -> list[UserMemory]:
    allowed = {item.upper() for item in categories} if categories else None
    items: list[dict] = []
    query_kwargs = {
        "KeyConditionExpression": Key("PK").eq(f"USER#{user_id}")
        & Key("SK").begins_with("MEMORY#"),
    }
    while True:
        response = _table_resource().query(**query_kwargs)
        items.extend(response.get("Items") or [])
        last_key = response.get("LastEvaluatedKey")
        if not last_key:
            break
        query_kwargs["ExclusiveStartKey"] = last_key
    memories = [UserMemory.from_item(item) for item in items]
    if allowed:
        memories = [item for item in memories if item.category in allowed]
    return memories


def find_duplicate(user_id: str, fingerprint: str) -> UserMemory | None:
    for memory in list_memories(user_id):
        if memory.fingerprint == fingerprint:
            return memory
    return None


def upsert_memory(
    *,
    user_id: str,
    category: str,
    content: str,
    fingerprint: str,
) -> UserMemory:
    existing = find_duplicate(user_id, fingerprint)
    now = utc_now()
    if existing:
        existing.content = content
        existing.updated_at = now
        return save_memory(existing)
    memory = UserMemory(
        user_id=user_id,
        memory_id=uuid.uuid4().hex,
        category=category,  # type: ignore[arg-type]
        content=content,
        fingerprint=fingerprint,
        created_at=now,
        updated_at=now,
    )
    return save_memory(memory)


def delete_memory(memory: UserMemory) -> None:
    _table_resource().delete_item(Key={"PK": memory.pk(), "SK": memory.sk()})


def safe_list_memories(
    user_id: str, categories: list[str] | None = None
) -> list[UserMemory]:
    try:
        return list_memories(user_id, categories)
    except (ClientError, OSError, RuntimeError) as exc:
        logger.warning(
            "user memory list failed user_id=%s error=%s",
            user_id,
            exc.__class__.__name__,
        )
        return []


def safe_upsert_memory(
    *,
    user_id: str,
    category: str,
    content: str,
    fingerprint: str,
) -> UserMemory | None:
    try:
        return upsert_memory(
            user_id=user_id,
            category=category,
            content=content,
            fingerprint=fingerprint,
        )
    except (ClientError, OSError, RuntimeError) as exc:
        logger.warning(
            "user memory save failed user_id=%s error=%s",
            user_id,
            exc.__class__.__name__,
        )
        return None


def safe_delete_memory(memory: UserMemory) -> bool:
    try:
        delete_memory(memory)
        return True
    except (ClientError, OSError, RuntimeError) as exc:
        logger.warning(
            "user memory delete failed user_id=%s error=%s",
            memory.user_id,
            exc.__class__.__name__,
        )
        return False
