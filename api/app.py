"""Application factory. Everything that touches the outside world (the embedding model, the LLM,
the service per repository) is a parameter, so tests can substitute fakes."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from api import API_VERSION
from api.errors import install_error_handlers
from api.middleware import install_middleware
from api.registry import ApiRegistry
from api.routes import chat, evaluation, graph, impact, repos, search, system
from api.settings import ApiSettings, load_api_settings
from api.state import AppState
from core.memory.service import MemoryService
from core.semantic.config import index_dir
from services.embedding_service import EmbeddingService
from services.llm_service import LLMService

ROUTERS = (system, repos, search, chat, graph, impact, evaluation)


def default_embedder() -> EmbeddingService:
    from core.semantic.config import embedding_model_name  # noqa: PLC0415
    from services.embedding_service import SentenceTransformerEmbedder  # noqa: PLC0415

    return SentenceTransformerEmbedder(embedding_model_name())


def default_llm(provider_override: str | None = None) -> LLMService:
    from core.chat.config import create_llm_from_env  # noqa: PLC0415

    return create_llm_from_env(provider_override=provider_override)


def default_service(root: Path) -> MemoryService:
    from core.memory.config import load_memory_config  # noqa: PLC0415

    return MemoryService(root, embedder=None, config=load_memory_config())


def create_app(
    settings: ApiSettings | None = None,
    *,
    registry: ApiRegistry | None = None,
    embedder_factory: Callable[[], EmbeddingService] = default_embedder,
    llm_factory: Callable[[str | None], LLMService] = default_llm,
    service_factory: Callable[[Path], MemoryService] = default_service,
) -> FastAPI:
    settings = settings or load_api_settings()
    registry = registry or ApiRegistry(index_dir() / "api-registry.db")
    state = AppState(settings, registry, embedder_factory, llm_factory, service_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        state.close()

    app = FastAPI(
        title="AI Software Engineering Assistant API", version=API_VERSION, lifespan=lifespan
    )
    app.state.api = state
    install_error_handlers(app)
    install_middleware(app, settings)
    for module in ROUTERS:
        app.include_router(module.router)
    return app