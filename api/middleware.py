"""Request ids, access logging, a body-size guard and the last-resort 500 handler."""

from __future__ import annotations

import logging
import re
import time
import uuid

from fastapi import FastAPI, Request

from api.errors import error_response
from api.settings import ApiSettings

REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
access_log = logging.getLogger("api.access")
INTERNAL_MESSAGE = "Something went wrong on the server. Quote the request id when reporting it."


def install_middleware(app: FastAPI, settings: ApiSettings) -> None:
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        supplied = request.headers.get("x-request-id", "")
        request_id = supplied if REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.perf_counter()
        length = request.headers.get("content-length")
        try:
            if length is not None and not length.isdigit():
                response = error_response(400, "bad_request", "Invalid Content-Length.", request_id)
            elif length is not None and int(length) > settings.max_body_bytes:
                limit = settings.max_body_bytes
                message = f"The request body is larger than {limit} bytes."
                response = error_response(413, "payload_too_large", message, request_id)
            else:
                response = await call_next(request)
        except Exception:  # noqa: BLE001 - the last line of defence: log it, hide the details
            access_log.exception(
                "unhandled error id=%s %s %s", request_id, request.method, request.url.path
            )
            response = error_response(500, "internal_error", INTERNAL_MESSAGE, request_id)
        response.headers["X-Request-ID"] = request_id
        millis = (time.perf_counter() - started) * 1000
        access_log.info(
            "id=%s %s %s -> %s %.0fms",
            request_id, request.method, request.url.path, response.status_code, millis,
        )
        return response