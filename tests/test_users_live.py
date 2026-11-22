import os
import sys
import unittest
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _db_configured() -> bool:
    return all(
        os.getenv(name, "").strip()
        for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    )


@unittest.skipUnless(_db_configured(), "PostgreSQL environment is not configured")
class LiveUserServiceTests(unittest.TestCase):
    def test_list_active_users_includes_john_and_mary(self):
        from app.services.user_service import list_active_users

        users = list_active_users()
        by_id = {user["user_id"]: user for user in users}
        self.assertIn("john", by_id)
        self.assertIn("mary", by_id)
        self.assertEqual(by_id["john"]["full_name"], "John")
        self.assertEqual(by_id["john"]["role"], "EMPLOYEE")
        self.assertEqual(by_id["mary"]["full_name"], "Mary")
        self.assertEqual(by_id["mary"]["role"], "APPROVER")

    def test_mary_role_comes_from_postgres(self):
        from app.services.user_service import get_active_user

        user = get_active_user("mary")
        self.assertEqual(user["user_id"], "mary")
        self.assertEqual(user["role"], "APPROVER")

    def test_invalid_user_is_rejected(self):
        from app.services.user_service import UserNotFound, get_active_user

        with self.assertRaises(UserNotFound):
            get_active_user("not-a-real-user")


if __name__ == "__main__":
    unittest.main()
