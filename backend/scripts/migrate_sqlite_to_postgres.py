from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from sqlalchemy import MetaData, create_engine, inspect, text


def _read_sqlite_url(path: str) -> str:
    sqlite_path = Path(path).expanduser().resolve()
    return f"sqlite:///{sqlite_path.as_posix()}"


def _copy_legacy_files(source_root: Path, target_root: Path) -> None:
    if not source_root.exists():
        return

    target_root.mkdir(parents=True, exist_ok=True)
    for item in source_root.rglob("*"):
        relative_path = item.relative_to(source_root)
        destination = target_root / relative_path
        if item.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, destination)


def migrate(sqlite_path: str, postgres_url: str, files_src: str | None = None, files_dest: str | None = None) -> None:
    source_engine = create_engine(_read_sqlite_url(sqlite_path))
    target_url = postgres_url.replace("+asyncpg", "+psycopg2")
    target_engine = create_engine(target_url)

    source_metadata = MetaData()
    source_metadata.reflect(bind=source_engine)

    with target_engine.begin() as target_conn:
        source_metadata.create_all(bind=target_conn, checkfirst=True)

    inspector = inspect(target_engine)
    existing_tables = set(inspector.get_table_names())

    with source_engine.connect() as source_conn, target_engine.begin() as target_conn:
        for table in reversed(source_metadata.sorted_tables):
            target_conn.execute(text(f'DELETE FROM "{table.name}"'))

        for table in source_metadata.sorted_tables:
            if table.name not in existing_tables:
                table.create(bind=target_conn, checkfirst=True)

            rows = source_conn.execute(table.select()).mappings().all()
            if rows:
                target_conn.execute(table.insert(), [dict(row) for row in rows])

    if files_src and files_dest:
        _copy_legacy_files(Path(files_src), Path(files_dest))


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate SQLite data into PostgreSQL.")
    parser.add_argument("--sqlite", default="rtrp.db", help="Path to the SQLite database file")
    parser.add_argument("--postgres", required=True, help="Target PostgreSQL SQLAlchemy URL")
    parser.add_argument("--files-src", default=None, help="Source uploads directory to copy")
    parser.add_argument("--files-dest", default=None, help="Destination uploads directory")
    args = parser.parse_args()
    migrate(args.sqlite, args.postgres, args.files_src, args.files_dest)


if __name__ == "__main__":
    main()