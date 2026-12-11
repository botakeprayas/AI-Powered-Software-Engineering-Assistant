import re
from pathlib import Path

import pytest

from frontend.settings import FrontendSettings

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = (ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
API_FILE = ROOT / "docker" / "api.Dockerfile"
FRONT_FILE = ROOT / "docker" / "frontend.Dockerfile"


def service(name: str) -> str:
    pattern = rf"^  {re.escape(name)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|^[a-z]|\Z)"
    match = re.search(pattern, COMPOSE, re.MULTILINE | re.DOTALL)
    assert match, f"service {name} was not found"
    return match.group(1)


def test_published_ports_are_bound_to_localhost_only():
    mappings = []
    for line in COMPOSE.splitlines():
        found = re.match(r'^\s*-\s*"?([0-9.]+:\d+:\d+|\d+:\d+)"?\s*$', line)
        if found:
            mappings.append(found.group(1))
    assert mappings == ["127.0.0.1:8000:8000", "127.0.0.1:8502:8502"]


def test_no_secret_value_and_no_env_file_in_the_compose_file():
    assert not re.search(r"\bAPI_KEY\s*[:=]", COMPOSE)
    assert "env_file" not in COMPOSE
    assert "privileged" not in COMPOSE and "docker.sock" not in COMPOSE
    assert "secrets:\n  api_key:\n    file: ./secrets/api_key.txt" in COMPOSE


def test_the_key_reaches_both_services_only_as_a_secret_file_and_the_api_fails_closed():
    for name in ("api", "frontend"):
        block = service(name)
        assert "API_KEY_FILE: /run/secrets/api_key" in block and "- api_key" in block
        assert "no-new-privileges:true" in block and "- ALL" in block
    assert 'API_REQUIRE_KEY: "on"' in service("api")


def test_repositories_are_mounted_read_only_and_state_lives_in_volumes():
    api = service("api")
    assert ":/repos:ro" in api and ":/benchmarks:ro" in api
    assert "API_ALLOWED_ROOTS: /repos" in api
    assert "assistant_state:/var/lib/assistant" in api and "hf_cache:/var/lib/hf" in api
    assert "workers" not in api and "postgres" not in COMPOSE.lower()


def test_ollama_is_internal_the_model_pull_is_a_setup_step_and_the_api_does_not_wait_for_it():
    assert "ports:" not in service("ollama")
    pull = service("ollama-pull")
    assert 'profiles: ["setup"]' in pull and "service_healthy" in pull
    assert "depends_on" not in service("api")
    assert "OLLAMA_BASE_URL: ${STACK_OLLAMA_URL:-http://ollama:11434}" in service("api")
    assert "STACK_" in COMPOSE and "${OLLAMA_" not in COMPOSE  # no clash with the local .env


def test_the_frontend_waits_for_a_healthy_api_and_uses_the_private_name():
    block = service("frontend")
    assert "condition: service_healthy" in block and "API_URL: http://api:8000" in block


@pytest.mark.parametrize("path", [API_FILE, FRONT_FILE])
def test_dockerfiles_run_as_a_non_root_user_with_a_health_check_and_no_secrets(path):
    text = path.read_text(encoding="utf-8")
    assert "USER app" in text and "HEALTHCHECK" in text
    assert "API_KEY" not in text and "COPY .env" not in text and "COPY . " not in text
    assert "ADD http" not in text and "--workers" not in text


def test_the_frontend_image_has_no_engine_dependencies():
    text = FRONT_FILE.read_text(encoding="utf-8")
    assert "frontend/requirements.txt" in text and "sentence-transformers" not in text
    assert not re.search(r"COPY\s+(core|services|api)\b", text)
    api = API_FILE.read_text(encoding="utf-8")
    assert re.search(r"COPY\s+core\b", api) and "COPY frontend" not in api


def test_the_docker_context_excludes_secrets_environment_files_and_history():
    lines = {line.strip() for line in (ROOT / "docker" / ".dockerignore").read_text("utf-8").splitlines()}
    assert {".env", ".env.*", "secrets/", ".git", ".venv", "data/", "results/"} <= lines


def test_the_secrets_folder_is_ignored_by_git():
    ignored = {line.strip() for line in (ROOT / ".gitignore").read_text("utf-8").splitlines()}
    assert "secrets/" in ignored and ".env" in ignored


def test_the_gpu_override_only_adds_an_nvidia_reservation_to_ollama():
    text = (ROOT / "docker" / "docker-compose.gpu.yml").read_text(encoding="utf-8")
    assert "driver: nvidia" in text and "capabilities: [gpu]" in text
    assert "ollama:" in text and "api:" not in text and "ports:" not in text


def test_a_compose_service_name_is_a_private_host_but_a_dotted_name_is_not():
    private = FrontendSettings(api_url="http://api:8000", api_key="k" * 20)
    assert private.is_local and not private.sends_key_in_clear
    public = FrontendSettings(api_url="http://api.example.com:8000", api_key="k" * 20)
    assert not public.is_local and public.sends_key_in_clear
