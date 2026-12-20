"""SQL identifier checks and migration parsing without application services."""

import re

# This pattern is designed to be safe while supporting non-English identifiers
SQL_IDENTIFIER_PATTERN = re.compile(r"^[\w\u0080-\uFFFF]+$", re.UNICODE)

# Reserved SQL keywords that should not be used as identifiers
SQL_RESERVED_KEYWORDS = {
    "SELECT",
    "FROM",
    "WHERE",
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "CREATE",
    "TABLE",
    "INDEX",
    "VIEW",
    "UNION",
    "JOIN",
    "LEFT",
    "RIGHT",
    "INNER",
    "OUTER",
    "ORDER",
    "BY",
    "GROUP",
    "HAVING",
    "LIMIT",
    "OFFSET",
    "AS",
    "ON",
    "AND",
    "OR",
    "NOT",
    "NULL",
    "PRIMARY",
    "KEY",
    "FOREIGN",
    "REFERENCES",
    "CASCADE",
    "SET",
    "VALUES",
    "INTO",
    "EXISTS",
    "BETWEEN",
    "LIKE",
    "IN",
    "IS",
    "DISTINCT",
    "ALL",
}


def identifier_error(identifier: str) -> str | None:
    """Return the fixed reason used by the public logging wrapper."""
    if not identifier:
        return "empty"
    if len(identifier) > 64:
        return "length"
    if not SQL_IDENTIFIER_PATTERN.match(identifier):
        return "characters"
    if identifier.upper() in SQL_RESERVED_KEYWORDS:
        return "reserved"
    return None


def validate_identifier(identifier: str, identifier_type: str = "identifier") -> bool:
    """Validate the existing grammar; identifier_type is compatibility context."""
    return identifier_error(identifier) is None


def escape_identifier(identifier: str) -> str:
    """
    Escapes a SQL identifier by wrapping it in double quotes.
    Note: This should only be used after validation, not as a replacement for validation.

    Args:
        identifier: The identifier to escape

    Returns:
        str: The escaped identifier
    """
    # Replace any existing double quotes with two double quotes (SQL escaping)
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def split_migration_statements(
    script: str, *, error_type: type[Exception]
) -> list[str]:
    """Split a migration script into complete statements.

    Uses ``sqlite3.complete_statement`` over accumulated lines -- the same
    splitter the new-style migration steps already use for their on-disk
    ``.sql`` files -- so trigger bodies containing ``;`` stay intact.

    Args:
        script: The full migration script text.
        error_type: The caller's schema exception class for incomplete SQL.

    Returns:
        The statements in source order, each keeping its original text
        (leading comments included).

    Raises:
        Exception: The supplied error type if the script ends with an incomplete statement.
    """

    import sqlite3

    statements: list[str] = []
    pending = ""
    for line in script.splitlines(keepends=True):
        pending += line
        if sqlite3.complete_statement(pending):
            statements.append(pending)
            pending = ""
    if pending.strip():
        raise error_type("Migration script contains an incomplete SQL statement")
    return statements


def strip_leading_sql_noise(statement: str) -> str:
    """Return ``statement`` without its leading whitespace and comments.

    The migration scripts attach a header comment to the statement that
    follows it, so the raw chunk cannot be pattern-matched directly. Only the
    HEAD is trimmed; the statement handed to SQLite is always the original
    text, so ``sqlite_master.sql`` is unaffected.

    Args:
        statement: One complete statement, possibly comment-prefixed.

    Returns:
        The statement text starting at its first SQL token, or ``""`` when the
        chunk carries no SQL at all.
    """
    text = statement
    while True:
        text = text.lstrip()
        if text.startswith("--"):
            newline = text.find("\n")
            if newline == -1:
                return ""
            text = text[newline + 1 :]
            continue
        if text.startswith("/*"):
            end = text.find("*/")
            if end == -1:
                return ""
            text = text[end + 2 :]
            continue
        return text
