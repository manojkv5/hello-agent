"""Role-based tool authorization from PostgreSQL. Independent of tool implementations."""

from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass

from langchain_core.tools import StructuredTool

from app import identity
from app.db import get_connection
from app.security.auth_logging import log_auth_event, profile_id

logger = logging.getLogger(__name__)

ALLOWED_SOURCES = frozenset({"LOCAL", "MCP"})
REGISTERED_TOOL_SOURCES: dict[str, str] = {}

_request_profile: ContextVar[PermissionProfile | None] = ContextVar(
    "request_permission_profile", default=None
)

UNKNOWN_PROFILE = ""

GET_USER_FOR_AUTH = """
SELECT user_id, role, is_active
FROM users
WHERE user_id = %s
"""

GET_ROLE_TOOL_PERMISSIONS = """
SELECT tool_name, source
FROM role_tool_permissions
WHERE role = %s
"""


class UnauthorizedToolError(PermissionError):
    """Raised when the current user is not allowed to run a tool."""


class PermissionStoreUnavailable(RuntimeError):
    """Raised when PostgreSQL permission lookup fails. Fail closed."""


@dataclass(frozen=True)
class PermissionProfile:
    """Immutable effective tool permissions for one request."""

    user_id: str
    role: str
    tools: frozenset[tuple[str, str]]
    lookup_failed: bool = False

    @property
    def names(self) -> frozenset[str]:
        return frozenset(name for name, _source in self.tools)

    def cache_key(self) -> tuple[bool, frozenset[tuple[str, str]]]:
        """Reusable graph identity: permitted tools and fail-closed state, not user_id."""
        return (self.lookup_failed, self.tools)

    def allows(self, tool_name: str) -> bool:
        if self.lookup_failed:
            return False
        name = str(tool_name or "").strip()
        registered = registered_tool_source(name)
        if registered is None:
            return False
        return (name, registered) in self.tools


def empty_profile(user_id: str = "", *, lookup_failed: bool = False) -> PermissionProfile:
    return PermissionProfile(
        user_id=user_id,
        role="",
        tools=frozenset(),
        lookup_failed=lookup_failed,
    )


def _normalize_user_id(user_id: str | None) -> str:
    if not user_id or not str(user_id).strip():
        return UNKNOWN_PROFILE
    return str(user_id).strip().lower()


def current_user_id() -> str:
    try:
        user = identity.get_current_user()
    except RuntimeError:
        return UNKNOWN_PROFILE
    return _normalize_user_id((user or {}).get("user_id"))


def use_request_profile(profile: PermissionProfile):
    """Bind this request's profile for execution logs and checks on a shared graph."""
    return _request_profile.set(profile)


def reset_request_profile(token) -> None:
    _request_profile.reset(token)


def get_request_profile() -> PermissionProfile | None:
    return _request_profile.get()


def active_profile(captured: PermissionProfile) -> PermissionProfile:
    current = _request_profile.get()
    return current if current is not None else captured


def register_initialized_tools(local_tools, mcp_tools) -> None:
    """Record actual LOCAL and MCP tool sources from initialize(). Replaces any prior map."""
    sources: dict[str, str] = {}
    denied: set[str] = set()

    def _register(tools, source: str) -> None:
        seen_here: set[str] = set()
        for tool in tools or []:
            name = str(getattr(tool, "name", "") or "").strip()
            if not name:
                continue
            duplicate = name in seen_here or name in sources or name in denied
            if duplicate:
                log_auth_event(
                    "AUTH_CONFIG_WARNING",
                    logging.WARNING,
                    issue="duplicate_tool_registration",
                    tool=name,
                    source=source,
                )
                denied.add(name)
                sources.pop(name, None)
                continue
            seen_here.add(name)
            sources[name] = source

    _register(local_tools, "LOCAL")
    _register(mcp_tools, "MCP")
    REGISTERED_TOOL_SOURCES.clear()
    REGISTERED_TOOL_SOURCES.update(sources)


def registered_tool_source(tool_name: str) -> str | None:
    return REGISTERED_TOOL_SOURCES.get(str(tool_name or "").strip())


def _row_dict(cursor, row) -> dict:
    columns = [column.name for column in cursor.description]
    return dict(zip(columns, row))


def _permission_rows_to_tools(rows) -> frozenset[tuple[str, str]]:
    seen_names: list[str] = []
    matched: dict[str, str] = {}
    for row in rows or []:
        if isinstance(row, dict):
            tool_name = str(row.get("tool_name") or "").strip()
            source = str(row.get("source") or "").strip().upper()
        else:
            tool_name = str(row[0] or "").strip()
            source = str(row[1] or "").strip().upper()
        if not tool_name:
            continue
        seen_names.append(tool_name)
        if source not in ALLOWED_SOURCES:
            log_auth_event(
                "AUTH_CONFIG_WARNING",
                logging.WARNING,
                issue="invalid_source",
                tool=tool_name,
                source=source or "-",
            )
            continue
        expected = registered_tool_source(tool_name)
        if expected is None:
            log_auth_event(
                "AUTH_CONFIG_WARNING",
                logging.WARNING,
                issue="unknown_tool",
                tool=tool_name,
                source=source,
            )
            continue
        if expected != source:
            log_auth_event(
                "AUTH_CONFIG_WARNING",
                logging.WARNING,
                issue="source_mismatch",
                tool=tool_name,
                source=source,
                registered_source=expected,
            )
            continue
        matched.setdefault(tool_name, source)
    duplicates = {name for name in seen_names if seen_names.count(name) > 1}
    for name in duplicates:
        log_auth_event(
            "AUTH_CONFIG_WARNING",
            logging.WARNING,
            issue="duplicate_permission_row",
            tool=name,
        )
        matched.pop(name, None)
    return frozenset(matched.items())


def _query_permission_profile(user_id: str) -> PermissionProfile:
    uid = _normalize_user_id(user_id)
    if not uid:
        log_auth_event("AUTH_USER", user_id="-", role="-", is_active=False)
        log_auth_event(
            "AUTH_PERMISSIONS",
            user_id="-",
            role="-",
            permitted_tools="empty",
            decision="DENY_ALL",
        )
        return empty_profile()
    try:
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(GET_USER_FOR_AUTH, (uid,))
                user_row = cursor.fetchone()
                if user_row is None:
                    log_auth_event(
                        "AUTH_USER", user_id=uid, role="-", is_active=False
                    )
                    log_auth_event(
                        "AUTH_PERMISSIONS",
                        user_id=uid,
                        role="-",
                        permitted_tools="empty",
                        decision="DENY_ALL",
                    )
                    return empty_profile(uid)
                record = _row_dict(cursor, user_row)
                role = str(record.get("role") or "").strip()
                is_active = bool(record.get("is_active"))
                log_auth_event(
                    "AUTH_USER",
                    user_id=uid,
                    role=role or "-",
                    is_active=is_active,
                )
                if not is_active:
                    log_auth_event(
                        "AUTH_PERMISSIONS",
                        user_id=uid,
                        role=role or "-",
                        permitted_tools="empty",
                        decision="DENY_ALL",
                    )
                    return empty_profile(uid)
                if not role:
                    log_auth_event(
                        "AUTH_PERMISSIONS",
                        user_id=uid,
                        role="-",
                        permitted_tools="empty",
                        decision="DENY_ALL",
                    )
                    return empty_profile(uid)
                cursor.execute(GET_ROLE_TOOL_PERMISSIONS, (role,))
                rows = cursor.fetchall() or []
    except PermissionStoreUnavailable:
        raise
    except Exception:
        log_auth_event(
            "AUTH_DATABASE_ERROR",
            logging.ERROR,
            user_id=uid,
            error_category="permission_store_unavailable",
            decision="FAIL_CLOSED",
        )
        raise PermissionStoreUnavailable("Tool permissions are unavailable.") from None
    tools = _permission_rows_to_tools(rows)
    log_auth_event(
        "AUTH_PERMISSIONS",
        user_id=uid,
        role=role,
        permitted_tools=profile_id(tools),
        decision="ALLOW_PROFILE",
    )
    return PermissionProfile(
        user_id=uid,
        role=role,
        tools=tools,
        lookup_failed=False,
    )


def resolve_permission_profile(user_id: str | None = None) -> PermissionProfile:
    """Load permissions from PostgreSQL once. Callers must pass this profile downstream."""
    uid = _normalize_user_id(user_id) if user_id is not None else current_user_id()
    try:
        return _query_permission_profile(uid)
    except PermissionStoreUnavailable:
        log_auth_event(
            "AUTH_PERMISSIONS",
            user_id=uid or "-",
            role="-",
            permitted_tools="empty",
            decision="FAIL_CLOSED",
        )
        return empty_profile(uid, lookup_failed=True)


def permitted_tool_names(user_id: str | None = None) -> frozenset[str]:
    return resolve_permission_profile(user_id).names


def is_tool_allowed(
    tool_name: str,
    user_id: str | None = None,
    profile: PermissionProfile | None = None,
) -> bool:
    resolved = profile if profile is not None else resolve_permission_profile(user_id)
    return resolved.allows(tool_name)


def assert_tool_allowed(
    tool_name: str,
    profile: PermissionProfile,
) -> None:
    resolved = active_profile(profile)
    name = str(tool_name or "").strip()
    source = registered_tool_source(name) or "-"
    if resolved.lookup_failed:
        log_auth_event(
            "TOOL_AUTH_DENIED",
            logging.WARNING,
            user_id=resolved.user_id,
            role=resolved.role,
            tool_name=name or "-",
            source=source,
            decision="DENY",
            reason="permissions_unavailable",
        )
        raise UnauthorizedToolError("This action is not allowed.")
    if not resolved.allows(tool_name):
        reason = "unknown_tool" if source == "-" else "tool_not_permitted"
        log_auth_event(
            "TOOL_AUTH_DENIED",
            logging.WARNING,
            user_id=resolved.user_id,
            role=resolved.role,
            tool_name=name or "-",
            source=source,
            decision="DENY",
            reason=reason,
        )
        raise UnauthorizedToolError("This action is not allowed.")


def filter_tools(
    tools: list,
    user_id: str | None = None,
    profile: PermissionProfile | None = None,
) -> list:
    resolved = profile if profile is not None else resolve_permission_profile(user_id)
    filtered = []
    for tool in tools:
        name = getattr(tool, "name", None)
        if resolved.allows(name):
            filtered.append(tool)
    return filtered


def _call_name(call) -> str:
    if isinstance(call, dict):
        return str(call.get("name") or "")
    return str(getattr(call, "name", "") or "")


def enforce_tool_calls(tool_calls, profile: PermissionProfile) -> None:
    """Reject any tool call not in the request's immutable permission profile."""
    for call in tool_calls or []:
        assert_tool_allowed(_call_name(call), profile)


def guard_tool(tool, profile: PermissionProfile):
    """Wrap a tool so invoke authorizes against the request profile when bound."""
    name = getattr(tool, "name", "unknown")
    description = getattr(tool, "description", None) or name
    args_schema = getattr(tool, "args_schema", None)

    def _payload(args, kwargs):
        if args and len(args) == 1 and isinstance(args[0], dict) and not kwargs:
            return args[0]
        if args and not kwargs:
            return args[0]
        return kwargs

    def _run(*args, **kwargs):
        resolved = active_profile(profile)
        assert_tool_allowed(name, resolved)
        started = time.perf_counter()
        success = True
        try:
            return tool.invoke(_payload(args, kwargs))
        except Exception:
            success = False
            raise
        finally:
            log_auth_event(
                "TOOL_EXECUTION",
                user_id=resolved.user_id,
                role=resolved.role,
                tool_name=name,
                source=registered_tool_source(name) or "-",
                decision="ALLOW",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                result="success" if success else "failure",
            )

    async def _arun(*args, **kwargs):
        resolved = active_profile(profile)
        assert_tool_allowed(name, resolved)
        started = time.perf_counter()
        success = True
        try:
            return await tool.ainvoke(_payload(args, kwargs))
        except Exception:
            success = False
            raise
        finally:
            log_auth_event(
                "TOOL_EXECUTION",
                user_id=resolved.user_id,
                role=resolved.role,
                tool_name=name,
                source=registered_tool_source(name) or "-",
                decision="ALLOW",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                result="success" if success else "failure",
            )

    return StructuredTool.from_function(
        func=_run,
        coroutine=_arun,
        name=name,
        description=description,
        args_schema=args_schema,
    )
