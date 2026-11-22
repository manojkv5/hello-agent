"""PostgreSQL connection settings shared by the API and scripts."""

import os
from contextlib import contextmanager
from pathlib import Path

import psycopg
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SSL_ROOT_CERT = PROJECT_ROOT / "global-bundle.pem"
REQUIRED_ENV = ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")


def load_connection_settings() -> dict:
    load_dotenv(PROJECT_ROOT / ".env")
    missing = [name for name in REQUIRED_ENV if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError(
            "Missing required database environment variables: " + ", ".join(missing)
        )
    if not SSL_ROOT_CERT.is_file():
        raise FileNotFoundError(f"SSL root certificate not found: {SSL_ROOT_CERT}")

    return {
        "host": os.environ["DB_HOST"].strip(),
        "port": int(os.environ["DB_PORT"].strip()),
        "dbname": os.environ["DB_NAME"].strip(),
        "user": os.environ["DB_USER"].strip(),
        "password": os.environ["DB_PASSWORD"],
        "sslmode": "verify-full",
        "sslrootcert": str(SSL_ROOT_CERT),
    }


def connect(settings: dict | None = None):
    return psycopg.connect(**(settings or load_connection_settings()))


@contextmanager
def get_connection():
    connection = connect()
    try:
        yield connection
    finally:
        connection.close()
