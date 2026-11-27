"""User-safe SQL security failures. Messages must not include SQL or SSN values."""


class SqlSecurityError(Exception):
    """Raised when generated SQL cannot be validated, authorized, or executed."""

    def __init__(self, message: str = "This query is not allowed."):
        super().__init__(message)


class SqlValidationError(SqlSecurityError):
    """SQL is missing, malformed, or uses a disallowed construct."""


class SqlAccessDenied(SqlSecurityError):
    """Policy or row-level rules forbid this query."""


class SqlExecutionError(SqlSecurityError):
    """Validated SQL could not be executed. Fail closed."""


class PolicyStoreUnavailable(SqlSecurityError):
    """security_policies could not be read. Fail closed."""
