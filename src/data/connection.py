from contextlib import contextmanager
import sqlite3


@contextmanager
def optimized_sqlite_conn(db_path: str):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
