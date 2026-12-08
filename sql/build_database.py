"""
build_database.py — SQLite database for sql/metrics.sql
========================================================
Builds data/youtube_trending.db with one table, `youtube_trending`
(the shared descriptive table from src/bi.py), and optionally runs every
query in sql/metrics.sql to prove they all execute.

Run:
    python sql/build_database.py          # build the database
    python sql/build_database.py --run    # build, then run every query
"""

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.bi import SQL_COLUMNS, build_bi_table
from src.config import SQLITE_PATH

SQL_FILE = Path(__file__).resolve().parent / "metrics.sql"


def to_sql_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select SQL_COLUMNS and make every value SQLite-friendly."""
    out = df.copy()
    out["publish_time"] = out["publish_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["trending_date"] = out["trending_dt"].dt.strftime("%Y-%m-%d")
    for c in out.columns:
        if out[c].dtype == bool:
            out[c] = out[c].astype(int)
    return out[SQL_COLUMNS]


def build_database(db_path=SQLITE_PATH, df: pd.DataFrame = None) -> Path:
    """Create (or replace) the youtube_trending table. Returns the DB path."""
    db_path = Path(db_path)
    db_path.parent.mkdir(exist_ok=True)
    table = to_sql_frame(build_bi_table(df))
    with sqlite3.connect(db_path) as con:
        table.to_sql("youtube_trending", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_category ON youtube_trending(category)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_channel  ON youtube_trending(channel_title)")
    return db_path


def split_statements(sql_text: str) -> list[str]:
    """Split a .sql file into complete statements (comment-aware)."""
    statements, buf = [], ""
    for line in sql_text.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            stmt = buf.strip()
            if any(l.strip() and not l.strip().startswith("--") for l in stmt.splitlines()):
                statements.append(stmt)
            buf = ""
    return statements


def run_all_queries(db_path=SQLITE_PATH, sql_file=SQL_FILE, verbose=True) -> list[pd.DataFrame]:
    """Execute every statement in metrics.sql; returns the result frames."""
    results = []
    with sqlite3.connect(db_path) as con:
        for i, stmt in enumerate(split_statements(Path(sql_file).read_text(encoding="utf-8")), 1):
            res = pd.read_sql_query(stmt, con)
            results.append(res)
            if verbose:
                print(f"\n-- Query {i}: {len(res)} rows")
                print(res.head(12).to_string(index=False))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="run every query in metrics.sql")
    args = ap.parse_args()
    path = build_database()
    print(f"Built {path}")
    if args.run:
        run_all_queries(path)
