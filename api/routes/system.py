"""Health, readiness and information. Health and readiness need no key (probes use them)."""

from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from api import API_VERSION
from api.schemas import InfoOut
from api.security import require_api_key
from core.semantic.config import embedding_model_name

router = APIRouter()


@router.get("/health", tags=["system"])
def health() -> dict:
    """Liveness: the process is up. It checks nothing else, on purpose."""
    return {"status": "ok"}


@router.get("/ready", tags=["system"])
def ready(request: Request) -> JSONResponse:
    state = request.app.state.api
    checks = {}
    try:
        state.registry.list()
        checks["registry"] = "ok"
    except Exception:  # noqa: BLE001 - reported as a failed check, not an exception
        checks["registry"] = "error"
    roots_ok = any(Path(root).is_dir() for root in state.settings.allowed_roots)
    checks["allowed_roots"] = "ok" if roots_ok else "no allowed folder exists"
    checks["embedding_model"] = "loaded" if state.embedder_loaded else "not loaded yet"
    good = checks["registry"] == "ok" and roots_ok
    body = {"status": "ready" if good else "not_ready", "checks": checks}
    return JSONResponse(status_code=200 if good else 503, content=body)


@router.get("/v1/info", response_model=InfoOut, tags=["system"],
            dependencies=[Depends(require_api_key)])
def info(request: Request) -> InfoOut:
    state = request.app.state.api
    try:
        llm = state.llm_factory(None)
        provider, model = llm.provider, llm.model_name
    except ValueError:  # a bad LLM setting in .env: say nothing rather than guess
        provider = model = None
    return InfoOut(
        api_version=API_VERSION, auth_required=bool(state.settings.api_key),
        allowed_roots=[str(root) for root in state.settings.allowed_roots],
        embedding_model=embedding_model_name(), embedding_loaded=state.embedder_loaded,
        llm_provider=provider, llm_model=model, mock_allowed=state.settings.allow_mock,
    )