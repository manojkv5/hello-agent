"""Interactive PostgreSQL query runner."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from setup_database import connect, load_connection_settings

EXIT_COMMANDS = {"exit", "quit"}


def format_table(columns: list[str], rows: list[tuple]) -> str:
    string_rows = [
        ["" if value is None else str(value) for value in row] for row in rows
    ]
    widths = [len(name) for name in columns]
    for row in string_rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def format_row(values: list[str]) -> str:
        return " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(values)
        )

    lines = [format_row(columns), "-+-".join("-" * width for width in widths)]
    lines.extend(format_row(row) for row in string_rows)
    return "\n".join(lines)


def execute_sql(connection, statement: str) -> None:
    sql = statement.strip().rstrip(";").strip()
    if not sql:
        return

    with connection.cursor() as cursor:
        cursor.execute(sql)
        if cursor.description:
            columns = [column.name for column in cursor.description]
            rows = cursor.fetchall()
            if rows:
                print(format_table(columns, rows))
            print(f"{len(rows)} row(s)")
        else:
            affected = cursor.rowcount if cursor.rowcount is not None else 0
            print(f"Statement succeeded. {affected} row(s) affected.")
    connection.commit()


def read_statement() -> str | None:
    lines: list[str] = []
    while True:
        prompt = "sql> " if not lines else "... "
        try:
            line = input(prompt)
        except EOFError:
            print()
            return None

        stripped = line.strip()
        if not lines and stripped.lower() in EXIT_COMMANDS:
            return None
        if not lines and not stripped:
            continue

        lines.append(line)
        joined = "\n".join(lines).strip()
        if joined.endswith(";") or stripped == "":
            return joined


def run_repl() -> None:
    settings = load_connection_settings()
    connection = connect(settings)
    print("Connected. Enter SQL ending with ';' or a blank line. Type exit or quit to leave.")
    try:
        while True:
            statement = read_statement()
            if statement is None:
                print("Goodbye.")
                return
            try:
                execute_sql(connection, statement)
            except Exception as exc:
                connection.rollback()
                print(f"Query failed: {exc}", file=sys.stderr)
    finally:
        connection.close()


def main() -> int:
    run_repl()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Database query runner failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
