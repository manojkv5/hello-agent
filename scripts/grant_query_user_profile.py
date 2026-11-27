from pathlib import Path

from app.db import get_connection

SQL_FILE = Path(__file__).resolve().parent / "sql" / "grant_query_user_profile.sql"

with get_connection() as connection:
    with connection:
        with connection.cursor() as cursor:
            cursor.execute(SQL_FILE.read_text(encoding="utf-8"))
print("query_user_profile tool permission granted for EMPLOYEE and APPROVER")
