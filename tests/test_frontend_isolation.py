import ast
import sys
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
ALLOWED = set(sys.stdlib_module_names) | {"streamlit", "httpx", "dotenv", "frontend"}


def imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_the_frontend_imports_no_engine_code_and_only_its_own_dependencies():
    files = sorted(FRONTEND.rglob("*.py"))
    assert len(files) >= 10
    for path in files:
        extra = imports_of(path) - ALLOWED
        assert not extra, f"{path.name} imports {sorted(extra)}"


def test_the_frontend_requirements_are_small_and_do_not_include_the_engine():
    lines = (FRONTEND / "requirements.txt").read_text(encoding="utf-8").splitlines()
    names = {line.split(">")[0].split("=")[0].strip().lower() for line in lines if line.strip()}
    assert names == {"streamlit", "httpx", "python-dotenv"}


def test_only_the_client_module_does_network_io():
    for path in sorted(FRONTEND.rglob("*.py")):
        if path.name == "client.py":
            continue
        assert "httpx" not in imports_of(path), path.name
        text = path.read_text(encoding="utf-8")
        assert "requests." not in text and "urllib" not in text