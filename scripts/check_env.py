from __future__ import annotations

import importlib.util
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_MODULES = [
    "fastapi",
    "uvicorn",
    "pydantic_settings",
    "sqlalchemy",
    "pymysql",
    "redis",
    "qdrant_client",
    "httpx",
    "pypdf",
    "docx",
]


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    problems: list[str] = []

    for module in REQUIRED_MODULES:
        if importlib.util.find_spec(module) is None:
            problems.append(f"missing package: {module}")

    if not (ROOT / ".env").exists():
        print("WARN: .env not found. Run: cp .env.example .env")

    for name, port in (("mysql", 3306), ("redis", 6379), ("qdrant", 6333)):
        state = "up" if _port_open("127.0.0.1", port) else "down"
        print(f"{name}: {state} (127.0.0.1:{port})")

    if problems:
        print("\n".join(problems))
        return 1

    print("Python dependencies: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
