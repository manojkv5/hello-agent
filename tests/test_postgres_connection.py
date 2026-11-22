import getpass
import sys
from pathlib import Path

import psycopg

HOST = "hello-agent-db.cyd62ayq4wng.us-east-1.rds.amazonaws.com"
PORT = 5432
DBNAME = "helloagent"
USER = "postgres"
SSL_ROOT_CERT = Path(__file__).resolve().parents[1] / "global-bundle.pem"


def connect_and_select_version() -> str:
    if not SSL_ROOT_CERT.is_file():
        raise FileNotFoundError(f"SSL root certificate not found: {SSL_ROOT_CERT}")

    password = getpass.getpass("PostgreSQL password: ")
    connection = psycopg.connect(
        host=HOST,
        port=PORT,
        dbname=DBNAME,
        user=USER,
        password=password,
        sslmode="verify-full",
        sslrootcert=str(SSL_ROOT_CERT),
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT version();")
            row = cursor.fetchone()
        return row[0] if row else ""
    finally:
        connection.close()


def main() -> int:
    version = connect_and_select_version()
    print("PostgreSQL connection succeeded.")
    print(f"PostgreSQL version: {version}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PostgreSQL connection failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
