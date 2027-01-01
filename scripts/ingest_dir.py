from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.db.session import SessionLocal  # noqa: E402
from app.services.ingestion import ingest_bytes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest all matching documents in a directory.")
    parser.add_argument("directory", help="Directory containing documents")
    parser.add_argument("--pattern", default="*.md", help="Filename glob pattern")
    args = parser.parse_args()

    directory = Path(args.directory)
    files = sorted(path for path in directory.glob(args.pattern) if path.is_file())
    if not files:
        print(f"No files matched {args.pattern} in {directory}")
        return 1

    db = SessionLocal()
    ok = 0
    failed = 0
    try:
        for index, path in enumerate(files, start=1):
            try:
                document = ingest_bytes(
                    db,
                    path.name,
                    path.read_bytes(),
                    "text/markdown",
                )
                print(
                    f"[{index}/{len(files)}] {path.name} -> "
                    f"id={document.id}, chunks={len(document.chunks)}, status={document.status}"
                )
                ok += 1
            except Exception as exc:
                db.rollback()
                print(f"[{index}/{len(files)}] {path.name} FAILED: {exc}")
                failed += 1
    finally:
        db.close()

    print(f"Done: {ok} ok, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
