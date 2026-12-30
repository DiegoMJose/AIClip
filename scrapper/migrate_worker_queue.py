"""One-shot migration: add the work-queue columns + edge relation to a live DB
(SQLAlchemy's create_all never ALTERs existing tables), then backfill statuses so
workers don't redo finished work. Idempotent — safe to re-run.

Run: cd scrapper && ../venv/bin/python migrate_worker_queue.py
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
from sqlalchemy import text
import database_models as dm

DDL = [
    "ALTER TABLE media_nodes ADD COLUMN IF NOT EXISTS index_status VARCHAR(16) DEFAULT 'pending'",
    "ALTER TABLE media_nodes ADD COLUMN IF NOT EXISTS trace_status VARCHAR(16) DEFAULT 'pending'",
    "ALTER TABLE media_nodes ADD COLUMN IF NOT EXISTS index_claimed_at TIMESTAMP",
    "ALTER TABLE media_nodes ADD COLUMN IF NOT EXISTS trace_claimed_at TIMESTAMP",
    "ALTER TABLE media_nodes ADD COLUMN IF NOT EXISTS work_error TEXT",
    "ALTER TABLE media_edges ADD COLUMN IF NOT EXISTS relation VARCHAR(20)",
    "CREATE INDEX IF NOT EXISTS idx_medianode_index_status ON media_nodes (index_status)",
    "CREATE INDEX IF NOT EXISTS idx_medianode_trace_status ON media_nodes (trace_status)",
]

BACKFILL = [
    # already-indexed sources are done
    ("index done", "UPDATE media_nodes SET index_status='done' WHERE index_status='pending' "
     "AND id IN (SELECT DISTINCT source_id FROM landmark_index)"),
    # too short to ever be a source
    ("index skip (short)", "UPDATE media_nodes SET index_status='skip' WHERE index_status='pending' "
     "AND duration IS NOT NULL AND duration < 120"),
    # children that already have an edge are traced
    ("trace done", "UPDATE media_nodes SET trace_status='done' WHERE trace_status='pending' "
     "AND id IN (SELECT DISTINCT child_id FROM media_edges)"),
    # Twitch VODs are canonical originals — never traced as children
    ("trace skip (vod)", "UPDATE media_nodes SET trace_status='skip' WHERE trace_status='pending' "
     "AND media_type='vod'"),
]

if __name__ == "__main__":
    eng = dm.create_database_engine()
    with eng.begin() as c:
        for ddl in DDL:
            c.execute(text(ddl))
        print("DDL applied")
        for label, sql in BACKFILL:
            n = c.execute(text(sql)).rowcount
            print(f"backfill {label}: {n} rows")
        for job in ("index", "trace"):
            rows = c.execute(text(
                f"SELECT {job}_status, count(*) FROM media_nodes GROUP BY {job}_status ORDER BY 2 DESC")).all()
            print(f"{job}_status:", dict(rows))
