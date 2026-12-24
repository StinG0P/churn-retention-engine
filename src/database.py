from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine

from src.config import settings


def get_engine(database_url: str | None = None) -> Engine:
    url = database_url or settings.database_url

    if url.startswith("sqlite:///"):
        db_path = Path(url.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, future=True)

        # SQLite disables FK enforcement per connection unless explicitly enabled
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine

    return create_engine(url, future=True, pool_pre_ping=True)


def run_sql_file(engine: Engine, sql_path: Path) -> pd.DataFrame:
    query = sql_path.read_text(encoding="utf-8").strip().rstrip(";")
    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn)
