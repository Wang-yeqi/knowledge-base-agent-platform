from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import inspect  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db import models  # noqa: E402,F401
from app.db.base import Base  # noqa: E402
from app.db.session import engine  # noqa: E402


def main() -> int:
    settings = get_settings()
    if settings.database_url.startswith("sqlite:///"):
        db_path = Path(settings.database_url.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        Base.metadata.create_all(bind=engine)
        tables = inspect(engine).get_table_names()
    except OperationalError as exc:
        print(
            "Cannot connect to the database. Check DATABASE_URL; "
            "if using Docker, is MySQL running?"
        )
        print(exc)
        return 1

    print("Tables:", ", ".join(sorted(tables)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
