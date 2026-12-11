"""Smoke-test a RUNNING stack through its HTTP API.

  python scripts\\stack_smoke.py --url http://127.0.0.1:8000 --key-file KEYFILE --path PATH
  add --chat to also ask a question (needs the model), and --mock with API_ALLOW_MOCK=on.

Example paths: KEYFILE = secrets\\api_key.txt, PATH = /repos/impact_sample.
Inside Docker the repository path is the CONTAINER path (/repos/...), not a Windows path.
Exit codes: 0 all steps passed, 4 a step failed, 2 the API is not reachable, 1 bad input.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.client import ApiClient, ApiClientError  # noqa: E402
from frontend.format import error_text  # noqa: E402


@dataclass(frozen=True)
class Step:
    name: str
    ok: bool
    detail: str


def run_smoke(
    client: ApiClient, path: str, query: str = "how is sales tax applied to an amount",
    chat: bool = False, mock: bool = False, log: Callable[[str], None] = print,
) -> list[Step]:
    steps: list[Step] = []
    found: dict = {}

    def step(name: str, check: Callable[[], tuple[bool, str]]) -> bool:
        try:
            ok, detail = check()
        except ApiClientError as exc:
            ok, detail = False, error_text(exc)
        steps.append(Step(name, ok, detail))
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        return ok

    def health() -> tuple[bool, str]:
        return client.health().get("status") == "ok", "the API process is up"

    def ready() -> tuple[bool, str]:
        body = client.ready()
        return body.get("status") == "ready", f"{body.get('status')} {body.get('checks')}"

    def info() -> tuple[bool, str]:
        body = client.info()
        model = f"{body['llm_provider']}/{body['llm_model']}"
        return True, f"auth_required={body['auth_required']}, model={model}"

    def ingest() -> tuple[bool, str]:
        result = client.ingest(path)
        found["id"] = result["repo"]["id"]
        return True, f"{result['symbols_total']} symbols, version {result['version']['label']}"

    def freshness() -> tuple[bool, str]:
        status = client.freshness(found["id"])["status"]
        return status == "fresh", f"index is {status}"

    def search() -> tuple[bool, str]:
        hits = client.search(found["id"], query, top_k=3)["hits"]
        return bool(hits), f"{len(hits)} hit(s); first: {hits[0]['qualname'] if hits else '-'}"

    def graph() -> tuple[bool, str]:
        count = client.graph_summary(found["id"])["version"]["symbol_count"]
        return count > 0, f"{count} symbols in the stored graph"

    def ask() -> tuple[bool, str]:
        answer = client.chat(found["id"], query, judge=False, mock=mock)
        label = answer["version"]["label"]
        return bool(answer["version"]), f"status {answer['status']}, version {label}"

    if not step("health", health):
        return steps
    step("ready", ready)
    step("info", info)
    if not step("index a repository", ingest):
        return steps
    step("index is fresh", freshness)
    step("search", search)
    step("graph", graph)
    if chat:
        step("chat", ask)
    return steps


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test a running stack")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--key-file")
    parser.add_argument("--path", required=True)
    parser.add_argument("--query", default="how is sales tax applied to an amount")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    key = (os.environ.get("API_KEY") or "").strip()
    if args.key_file:
        try:
            key = Path(args.key_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            print(f"ERROR: the key file could not be read: {exc.strerror or exc}", file=sys.stderr)
            return 1
    client = ApiClient(args.url, key, timeout=30.0, long_timeout=1800.0)
    steps = run_smoke(client, args.path, args.query, args.chat, args.mock)
    client.close()
    first = steps[0] if steps else None
    if first is not None and first.name == "health" and not first.ok:
        if "api_unreachable" in first.detail:
            return 2
    failed = [s.name for s in steps if not s.ok]
    print("All steps passed." if not failed else f"FAILED: {', '.join(failed)}")
    return 0 if not failed else 4


if __name__ == "__main__":
    sys.exit(main())