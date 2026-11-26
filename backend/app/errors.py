from __future__ import annotations


class ApiError(Exception):
    """An error with a stable machine-readable code, rendered as the ErrorResponse envelope."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
