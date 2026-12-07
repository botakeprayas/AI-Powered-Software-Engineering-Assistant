"""One error shape for every failure, and handlers that never leak internals."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class ApiError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(
        self, message: str, *, code: str | None = None, status_code: int | None = None,
        details: object | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code
        self.details = details


class BadRequest(ApiError):
    status_code, code = 400, "bad_request"


class Unauthorized(ApiError):
    status_code, code = 401, "unauthorized"


class Forbidden(ApiError):
    status_code, code = 403, "forbidden"


class NotFound(ApiError):
    status_code, code = 404, "not_found"


class Conflict(ApiError):
    status_code, code = 409, "conflict"


class Unavailable(ApiError):
    status_code, code = 503, "unavailable"


def request_id_of(request: Request) -> str:
    return getattr(request.state, "request_id", "-")


def error_response(
    status: int, code: str, message: str, request_id: str, details: object | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body: dict = {"error": {"code": code, "message": message, "request_id": request_id}}
    if details:
        body["error"]["details"] = details
    merged = {**(headers or {}), "X-Request-ID": request_id}
    return JSONResponse(status_code=status, content=body, headers=merged)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(
            exc.status_code, exc.code, exc.message, request_id_of(request), exc.details
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Only the field and the rule are returned. The rejected value is never echoed back.
        details = [
            {
                "field": ".".join(str(p) for p in error.get("loc", ()) if p != "body"),
                "message": str(error.get("msg", "invalid")),
            }
            for error in exc.errors()
        ]
        return error_response(
            422, "validation_error", "The request is not valid.", request_id_of(request), details
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        headers = dict(exc.headers) if exc.headers else None
        return error_response(
            exc.status_code, code, str(exc.detail), request_id_of(request), headers=headers
        )