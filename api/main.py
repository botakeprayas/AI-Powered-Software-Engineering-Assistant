"""uvicorn entry point. Run exactly ONE worker process (see the Phase 10 notes):

    uvicorn api.main:create --factory --host 127.0.0.1 --port 8000
"""

from fastapi import FastAPI

from api.app import create_app
from api.settings import load_api_settings
from core.logging_config import setup_logging


def create() -> FastAPI:
    settings = load_api_settings()
    setup_logging(settings.log_level)
    return create_app(settings)