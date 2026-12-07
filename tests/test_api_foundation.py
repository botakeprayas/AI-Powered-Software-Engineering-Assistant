import os

import pytest
from api_helpers import KEY, open_api

from api.errors import BadRequest, Forbidden
from api.security import resolve_inside
from api.settings import ApiSettings, load_api_settings


def load(env: dict):
    return load_api_settings(env, env_file=None)


def test_settings_defaults_and_the_key_is_never_printed():
    settings = load({})
    assert settings.api_key == "" and not settings.require_key and not settings.allow_mock
    assert settings.lock_wait_seconds == 30.0 and len(settings.allowed_roots) == 1
    assert "s" * 24 not in repr(ApiSettings(api_key="s" * 24))


def test_a_secret_can_come_from_a_file_and_roots_from_the_path_list(tmp_path):
    keyfile = tmp_path / "key.txt"
    keyfile.write_text("x" * 20 + "\n", encoding="utf-8")
    roots = f"{tmp_path}{os.pathsep}{tmp_path / 'b'}"
    settings = load({"API_KEY_FILE": str(keyfile), "API_ALLOWED_ROOTS": roots,
                     "API_REQUIRE_KEY": "on", "API_LOCK_WAIT_SECONDS": "5"})
    assert settings.api_key == "x" * 20 and settings.require_key
    assert len(settings.allowed_roots) == 2 and settings.lock_wait_seconds == 5.0


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"API_KEY": "short"}, "at least 16"),
        ({"API_REQUIRE_KEY": "on"}, "no key is set"),
        ({"API_KEY": "k" * 20, "API_KEY_FILE": "x"}, "only one of"),
        ({"API_KEY_FILE": "no_such_file.txt"}, "could not be read"),
        ({"API_REQUIRE_KEY": "maybe"}, "on or off"),
        ({"API_LOCK_WAIT_SECONDS": "soon"}, "must be a number"),
        ({"API_MAX_BODY_BYTES": "10"}, "between 1024"),
    ],
)
def test_bad_settings_are_rejected_with_a_clear_message(env, message):
    with pytest.raises(ValueError, match=message):
        load(env)


def test_the_path_rule_compares_whole_parts_and_resolves_dots(tmp_path):
    root = tmp_path / "data"
    (root / "repo").mkdir(parents=True)
    assert resolve_inside(str(root / "repo"), [root]) == (root / "repo").resolve()
    assert resolve_inside(str(root), [root]) == root.resolve()
    for outside in (tmp_path, tmp_path / "data-evil", root / ".." / "x"):
        with pytest.raises(Forbidden) as error:
            resolve_inside(str(outside), [root])
        assert error.value.code == "path_not_allowed"
    with pytest.raises(BadRequest):
        resolve_inside("bad\x00path", [root])


def test_health_ready_and_info_need_no_secrets_in_the_output(tmp_path):
    with open_api(tmp_path, api_key=KEY) as api:
        assert api.client.get("/health").json() == {"status": "ok"}
        ready = api.client.get("/ready")
        assert ready.status_code == 200 and ready.json()["checks"]["registry"] == "ok"
        info = api.client.get("/v1/info", headers={"X-API-Key": KEY})
        body = info.json()
        assert info.status_code == 200 and body["auth_required"] is True
        assert body["llm_provider"] == "mock" and KEY not in info.text


def test_the_api_key_is_required_when_one_is_configured(tmp_path):
    with open_api(tmp_path, api_key=KEY) as api:
        client = api.client
        denied = client.get("/v1/repos")
        assert denied.status_code == 401 and denied.json()["error"]["code"] == "unauthorized"
        assert client.get("/v1/repos", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/v1/repos", headers={"X-API-Key": KEY}).json() == []
    with open_api(tmp_path / "open") as api:  # no key configured: open for local use
        assert api.client.get("/v1/repos").status_code == 200


def test_every_error_has_the_same_shape_and_a_request_id(tmp_path):
    with open_api(tmp_path) as api:
        missing = api.client.get("/nope")
        error = missing.json()["error"]
        assert missing.status_code == 404 and error["code"] == "not_found"
        assert error["request_id"] == missing.headers["x-request-id"]
        assert api.client.delete("/health").json()["error"]["code"] == "method_not_allowed"
        bad_id = api.client.get("/v1/repos/NOTANID/freshness")
        assert bad_id.status_code == 422 and bad_id.json()["error"]["code"] == "validation_error"


def test_request_ids_are_kept_when_valid_and_replaced_when_not(tmp_path):
    with open_api(tmp_path) as api:
        kept = api.client.get("/health", headers={"X-Request-ID": "trace-123"})
        assert kept.headers["x-request-id"] == "trace-123"
        replaced = api.client.get("/health", headers={"X-Request-ID": "bad id with spaces!"})
        assert replaced.headers["x-request-id"] not in ("", "bad id with spaces!")
        assert api.client.get("/health").headers["x-request-id"]


def test_validation_errors_name_the_field_but_never_echo_the_value(tmp_path):
    with open_api(tmp_path) as api:
        body = {"path": str(tmp_path), "secret_value": "TOPSECRET"}
        response = api.client.post("/v1/repos", json=body)
        assert response.status_code == 422 and "TOPSECRET" not in response.text
        assert response.json()["error"]["details"][0]["field"] == "secret_value"
        empty = api.client.post("/v1/repos", json={"path": "   "})
        assert empty.status_code == 422 and empty.json()["error"]["details"][0]["field"] == "path"


def test_a_body_over_the_limit_is_refused_before_it_is_read(tmp_path):
    with open_api(tmp_path, max_body_bytes=1024) as api:
        response = api.client.post("/v1/repos", json={"path": "x" * 5000})
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "payload_too_large"