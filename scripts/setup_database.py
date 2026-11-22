"""Initialize the PostgreSQL schema for purchase-order approval."""

import sys
from pathlib import Path

from psycopg import sql

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import connect, load_connection_settings
from app.services.agent.purchase_order_service import ensure_purchase_order_id_sequence
from app.services.rag.rag_repository import ensure_schema as ensure_rag_schema

SAMPLE_USERS = (
    ("john", "john@example.com", "John", "EMPLOYEE"),
    ("mary", "mary@example.com", "Mary", "APPROVER"),
)

CREATE_USERS_TABLE = """
CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(100) PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    full_name VARCHAR(150) NOT NULL,
    role VARCHAR(20) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT users_role_check
        CHECK (role IN ('EMPLOYEE', 'APPROVER', 'ADMIN'))
)
"""

CREATE_PURCHASE_ORDERS_TABLE = """
CREATE TABLE IF NOT EXISTS purchase_orders (
    order_id VARCHAR(30) PRIMARY KEY,
    description VARCHAR(255) NOT NULL,
    amount NUMERIC(12, 2) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'PENDING',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT purchase_orders_amount_check CHECK (amount > 0),
    CONSTRAINT purchase_orders_status_check
        CHECK (status IN ('PENDING', 'APPROVAL_REQUIRED', 'APPROVED', 'REJECTED'))
)
"""

CREATE_APPROVAL_REQUESTS_TABLE = """
CREATE TABLE IF NOT EXISTS approval_requests (
    approval_id UUID PRIMARY KEY,
    order_id VARCHAR(30) NOT NULL
        REFERENCES purchase_orders (order_id),
    employee_user_id VARCHAR(100) NOT NULL
        REFERENCES users (user_id),
    approver_user_id VARCHAR(100)
        REFERENCES users (user_id),
    conversation_id VARCHAR(255) NOT NULL,
    thread_id VARCHAR(255) NOT NULL UNIQUE,
    status VARCHAR(20) NOT NULL DEFAULT 'PENDING',
    requested_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    decided_at TIMESTAMPTZ,
    decision_comment TEXT,
    CONSTRAINT approval_requests_status_check
        CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED'))
)
"""

INDEXES = (
    ("idx_approval_requests_order_id", "order_id"),
    ("idx_approval_requests_status", "status"),
    ("idx_approval_requests_employee_user_id", "employee_user_id"),
    ("idx_approval_requests_approver_user_id", "approver_user_id"),
)

INSERT_SAMPLE_USER = """
INSERT INTO users (user_id, email, full_name, role)
VALUES (%s, %s, %s, %s)
ON CONFLICT (user_id) DO NOTHING
"""



def create_tables(cursor) -> None:
    cursor.execute(CREATE_USERS_TABLE)
    print("Ensured table exists: users")
    cursor.execute(CREATE_PURCHASE_ORDERS_TABLE)
    print("Ensured table exists: purchase_orders")
    cursor.execute(CREATE_APPROVAL_REQUESTS_TABLE)
    print("Ensured table exists: approval_requests")


def create_purchase_order_id_sequence(cursor) -> None:
    ensure_purchase_order_id_sequence(cursor)
    print("Ensured sequence exists: purchase_order_id_seq")


def create_indexes(cursor) -> None:
    for index_name, column_name in INDEXES:
        cursor.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {} ON approval_requests ({})"
            ).format(sql.Identifier(index_name), sql.Identifier(column_name))
        )
        print(f"Ensured index exists: {index_name}")


def insert_sample_users(cursor) -> None:
    for user in SAMPLE_USERS:
        cursor.execute(INSERT_SAMPLE_USER, user)
        print(f"Ensured sample user exists: {user[0]}")


def setup_schema() -> None:
    settings = load_connection_settings()
    connection = connect(settings)
    try:
        with connection:
            with connection.cursor() as cursor:
                create_tables(cursor)
                create_purchase_order_id_sequence(cursor)
                create_indexes(cursor)
                insert_sample_users(cursor)
        ensure_rag_schema()
        print("Ensured table exists: rag_document_chunks")
        print("Database schema setup completed successfully.")
    finally:
        connection.close()


def main() -> int:
    setup_schema()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Database schema setup failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
