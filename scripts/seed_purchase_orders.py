"""Insert sample purchase orders into PostgreSQL."""

import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from setup_database import connect, load_connection_settings

SAMPLE_ORDERS = (
    ("PO-1001", "Laptop purchase", Decimal("2500.00")),
    ("PO-1002", "Office supplies", Decimal("350.00")),
    ("PO-1003", "Software licenses", Decimal("5000.00")),
    ("PO-1004", "Monitor purchase", Decimal("750.00")),
    ("PO-1005", "Enterprise software", Decimal("15000.00")),
)

INSERT_ORDER = """
INSERT INTO purchase_orders (order_id, description, amount, status)
VALUES (%s, %s, %s, %s)
ON CONFLICT (order_id) DO NOTHING
"""


def seed_purchase_orders() -> int:
    settings = load_connection_settings()
    connection = connect(settings)
    inserted = 0
    try:
        with connection:
            with connection.cursor() as cursor:
                for order_id, description, amount in SAMPLE_ORDERS:
                    cursor.execute(
                        INSERT_ORDER,
                        (order_id, description, amount, "PENDING"),
                    )
                    inserted += cursor.rowcount
        print(f"Inserted {inserted} new purchase order(s).")
        return inserted
    finally:
        connection.close()


def main() -> int:
    seed_purchase_orders()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Purchase order seed failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
