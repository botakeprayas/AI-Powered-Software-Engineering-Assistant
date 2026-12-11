"""The only place the frontend does network I/O. It imports no engine code."""

from __future__ import annotations

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"


class ApiClientError(Exception):
    """Any failure to get an answer: the API said no, or it could not be reached."""

    def __init__(
        self, status: int, code: str, message: str, request_id: str = "",
        details: object | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status  # 0 means no HTTP answer at all
        self.code = code
        self.message = message
        self.request_id = request_id
        self.details = details


def _error_from(response: httpx.Response) -> ApiClientError:
    request_id = response.headers.get("x-request-id", "")
    try:
        body = response.json()
    except ValueError:
        body = None
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and "message" in error:
        return ApiClientError(
            response.status_code, str(error.get("code", "http_error")), str(error["message"]),
            str(error.get("request_id", request_id)), error.get("details"),
        )
    message = f"The API answered with HTTP {response.status_code}."
    return ApiClientError(response.status_code, "http_error", message, request_id, body)


class ApiClient:
    def __init__(
        self, base_url: str = DEFAULT_URL, api_key: str = "", *, timeout: float = 30.0,
        long_timeout: float = 1800.0, http: httpx.Client | None = None,
    ) -> None:
        self._owns_http = http is None
        self._http = http if http is not None else httpx.Client(
            base_url=base_url, follow_redirects=False
        )
        self._key = api_key
        self._timeout = timeout
        self._long = long_timeout

    def __repr__(self) -> str:  # the key is never shown
        return f"ApiClient({str(self._http.base_url)!r})"

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def _request(
        self, method: str, path: str, *, json=None, params=None, long: bool = False,
        text: bool = False,
    ):
        timeout = self._long if long else self._timeout
        headers = {"Accept": "text/plain" if text else "application/json"}
        if self._key:
            headers["X-API-Key"] = self._key
        try:
            response = self._http.request(
                method, path, json=json, params=params, headers=headers, timeout=timeout
            )
        except httpx.TimeoutException as exc:
            message = f"The API did not answer within {timeout:.0f} seconds."
            raise ApiClientError(0, "timeout", message) from exc
        except httpx.TransportError as exc:
            message = f"Cannot reach the API at {self._http.base_url}. Is it running?"
            raise ApiClientError(0, "api_unreachable", message) from exc
        if response.status_code >= 400:
            raise _error_from(response)
        if response.status_code == 204:
            return None
        return response.text if text else response.json()

    # ---- system -------------------------------------------------------------------
    def health(self) -> dict:
        return self._request("GET", "/health")

    def ready(self) -> dict:
        try:
            return self._request("GET", "/ready")
        except ApiClientError as exc:
            if exc.status == 503 and isinstance(exc.details, dict):
                return exc.details  # /ready answers 503 with its own check list
            raise

    def info(self) -> dict:
        return self._request("GET", "/v1/info")

    # ---- repositories -------------------------------------------------------------
    def ingest(self, path: str, force_full: bool = False) -> dict:
        body = {"path": path, "force_full": force_full}
        return self._request("POST", "/v1/repos", json=body, long=True)

    def list_repos(self) -> list[dict]:
        return self._request("GET", "/v1/repos")

    def delete_repo(self, repo_id: str) -> None:
        self._request("DELETE", f"/v1/repos/{repo_id}")

    def freshness(self, repo_id: str) -> dict:
        return self._request("GET", f"/v1/repos/{repo_id}/freshness")

    # ---- search and chat ----------------------------------------------------------
    def search(
        self, repo_id: str, query: str, mode: str = "hybrid", top_k: int = 5,
        include_code: bool = False, check_freshness: bool = True,
    ) -> dict:
        body = {"query": query, "mode": mode, "top_k": top_k, "include_code": include_code,
                "check_freshness": check_freshness}
        return self._request("POST", f"/v1/repos/{repo_id}/search", json=body)

    def chat(
        self, repo_id: str, question: str, policy: str | None = None, judge: bool = True,
        reuse: bool = False, mock: bool = False,
    ) -> dict:
        body = {"question": question, "judge": judge, "reuse": reuse, "mock": mock}
        if policy:
            body["policy"] = policy
        return self._request("POST", f"/v1/repos/{repo_id}/chat", json=body, long=True)

    def answers(self, repo_id: str, limit: int = 20) -> list[dict]:
        return self._request("GET", f"/v1/repos/{repo_id}/answers", params={"limit": limit})

    def answer(self, repo_id: str, answer_id: int) -> dict:
        return self._request("GET", f"/v1/repos/{repo_id}/answers/{answer_id}")

    # ---- graph and impact ---------------------------------------------------------
    def graph_summary(self, repo_id: str) -> dict:
        return self._request("GET", f"/v1/repos/{repo_id}/graph/summary")

    def symbols(self, repo_id: str, q: str = "", limit: int = 50) -> dict:
        params = {"q": q, "limit": limit}
        return self._request("GET", f"/v1/repos/{repo_id}/graph/symbols", params=params)

    def neighbors(self, repo_id: str, symbol: str) -> dict:
        params = {"symbol": symbol}
        return self._request("GET", f"/v1/repos/{repo_id}/graph/neighbors", params=params)

    def dependents(self, repo_id: str, symbol: str, max_depth: int = 4) -> dict:
        params = {"symbol": symbol, "max_depth": max_depth}
        return self._request("GET", f"/v1/repos/{repo_id}/graph/dependents", params=params)

    def impact(
        self, repo_id: str, diff: str, base: str = "auto", use_git: bool = True,
        use_ruff: bool = True, max_depth: int = 4,
    ) -> dict:
        body = {"diff": diff, "base": base, "use_git": use_git, "use_ruff": use_ruff,
                "max_depth": max_depth}
        return self._request("POST", f"/v1/repos/{repo_id}/impact", json=body, long=True)

    # ---- evaluation (read-only) ---------------------------------------------------
    def benchmarks(self) -> list[str]:
        return self._request("GET", "/v1/eval/benchmarks")

    def validate_benchmark(
        self, benchmark: str, repos: dict[str, str] | None = None, strict: bool = False
    ) -> dict:
        body = {"benchmark": benchmark, "repos": repos or {}, "strict": strict}
        return self._request("POST", "/v1/eval/benchmarks/validate", json=body)

    def runs(self) -> list[dict]:
        return self._request("GET", "/v1/eval/runs")

    def run(self, run_id: str) -> dict:
        return self._request("GET", f"/v1/eval/runs/{run_id}")

    def report(self, run_id: str) -> str:
        return self._request("GET", f"/v1/eval/runs/{run_id}/report", text=True)