"""Look up development users from PostgreSQL. Never trust a client-supplied role."""

from app.db import get_connection

LIST_ACTIVE_USERS = """
SELECT user_id, full_name, role
FROM users
WHERE is_active = TRUE
ORDER BY full_name
"""

GET_USER = """
SELECT user_id, full_name, role, is_active
FROM users
WHERE user_id = %s
"""


class UserNotFound(Exception):
    """Raised when user_id is not in the users table."""


class UserInactive(Exception):
    """Raised when the user exists but is_active is false."""


def _row_to_user(row) -> dict:
    return {
        "user_id": row["user_id"],
        "full_name": row["full_name"],
        "role": row["role"],
    }


def list_active_users() -> list[dict]:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(LIST_ACTIVE_USERS)
            columns = [column.name for column in cursor.description]
            return [
                _row_to_user(dict(zip(columns, row)))
                for row in cursor.fetchall()
            ]


def get_active_user(user_id: str) -> dict:
    """Load a user from PostgreSQL and reject unknown or inactive accounts."""
    requested_id = (user_id or "").strip()
    if not requested_id:
        raise UserNotFound(user_id)

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(GET_USER, (requested_id,))
            row = cursor.fetchone()
            if row is None:
                raise UserNotFound(requested_id)
            columns = [column.name for column in cursor.description]
            record = dict(zip(columns, row))

    if not record["is_active"]:
        raise UserInactive(requested_id)
    return _row_to_user(record)
