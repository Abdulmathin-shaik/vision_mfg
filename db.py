"""
db.py — Shared database for production app (port 8000) and engineering app (port 8001).
Both apps import this module. init_db() is safe to call multiple times (idempotent).
"""

import sqlite3
import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH  = os.path.join(BASE_DIR, "inspections.db")
CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _add_column_if_missing(conn, table: str, column: str, definition: str):
    """Safely add a column to an existing table without failing if it exists."""
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        logger.info(f"Added column {table}.{column}")


def init_db():
    with get_conn() as conn:
        # ── inspections (existing table — add new columns if missing) ─────────
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp            TEXT    NOT NULL,
                chamber_id           TEXT    NOT NULL,
                station              TEXT    NOT NULL,
                part                 TEXT    NOT NULL,
                overall_status       TEXT,
                detections           TEXT,
                confidence_avg       REAL,
                total_detections     INTEGER,
                image_path           TEXT,
                annotated_image_path TEXT,
                model_used           TEXT
            )
        """)
        _add_column_if_missing(conn, "inspections", "framework",     "TEXT DEFAULT 'yolo'")
        _add_column_if_missing(conn, "inspections", "anomaly_score", "REAL")
        _add_column_if_missing(conn, "inspections", "raw_scores",    "TEXT DEFAULT '{}'")

        # ── model_registry ────────────────────────────────────────────────────
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_registry (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                station         TEXT    NOT NULL,
                part            TEXT    NOT NULL,
                framework       TEXT    NOT NULL,
                version         INTEGER NOT NULL,
                model_path      TEXT    NOT NULL,
                threshold       REAL    NOT NULL DEFAULT 0.25,
                metrics         TEXT    DEFAULT '{}',
                mlflow_run_id   TEXT,
                training_job_id INTEGER,
                notes           TEXT,
                created_at      TEXT    NOT NULL,
                is_active       INTEGER NOT NULL DEFAULT 0
            )
        """)

        # ── training_jobs ─────────────────────────────────────────────────────
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_jobs (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                station         TEXT    NOT NULL,
                part            TEXT    NOT NULL,
                framework       TEXT    NOT NULL,
                status          TEXT    NOT NULL DEFAULT 'queued',
                hyperparams     TEXT    DEFAULT '{}',
                log_path        TEXT,
                output_path     TEXT,
                mlflow_run_id   TEXT,
                error_message   TEXT,
                created_at      TEXT    NOT NULL,
                started_at      TEXT,
                completed_at    TEXT
            )
        """)

        conn.commit()
    logger.info("Database initialised (WAL mode)")


# ── Helpers ────────────────────────────────────────────────────────────────────

def next_version(station: str, part: str) -> int:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT MAX(version) FROM model_registry WHERE station=? AND part=?",
            (station, part)
        ).fetchone()
    return (row[0] or 0) + 1


def registry_insert(data: dict) -> int:
    with get_conn() as conn:
        cur = conn.execute("""
            INSERT INTO model_registry
            (station, part, framework, version, model_path, threshold,
             metrics, mlflow_run_id, training_job_id, notes, created_at, is_active)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,0)
        """, (
            data["station"], data["part"], data["framework"],
            data["version"], data["model_path"], data.get("threshold", 0.25),
            json.dumps(data.get("metrics", {})), data.get("mlflow_run_id"),
            data.get("training_job_id"), data.get("notes", ""),
            datetime.now().isoformat(),
        ))
        conn.commit()
        return cur.lastrowid


def activate_version(registry_id: int) -> None:
    """
    Sets is_active=1 for this entry, 0 for all others with same (station, part).
    Rewrites model_config.json atomically, then signals app.py to clear its cache.
    """
    with get_conn() as conn:
        row = dict(conn.execute(
            "SELECT * FROM model_registry WHERE id=?", (registry_id,)
        ).fetchone())

        # Deactivate sibling versions
        conn.execute(
            "UPDATE model_registry SET is_active=0 WHERE station=? AND part=?",
            (row["station"], row["part"])
        )
        conn.execute(
            "UPDATE model_registry SET is_active=1 WHERE id=?",
            (registry_id,)
        )
        conn.commit()

    _write_model_config()

    # Ask app.py to drop the stale cached adapter for this station/part
    _signal_reload(row["station"], row["part"])
    logger.info(f"Activated model_registry #{registry_id} for {row['station']}/{row['part']}")


def _write_model_config() -> None:
    """Reads all active registry entries and rewrites model_config.json atomically."""
    tmp = CONFIG_PATH + ".tmp"

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM model_registry WHERE is_active=1"
        ).fetchall()

    stations: dict = {}
    for r in rows:
        s, p = r["station"], r["part"]
        if s not in stations:
            stations[s] = {}
        stations[s][p] = {
            "framework":    r["framework"],
            "model_path":   r["model_path"],
            "threshold":    r["threshold"],
            "version_id":   r["id"],
            "version":      r["version"],
            "activated_at": datetime.now().isoformat(),
        }

    config = {
        "version":            2,
        "updated_at":         datetime.now().isoformat(),
        "default_framework":  "yolo",
        "default_model_path": "best.pt",
        "stations":           stations,
    }

    with open(tmp, "w") as f:
        json.dump(config, f, indent=2)
    os.replace(tmp, CONFIG_PATH)
    logger.info(f"model_config.json updated ({len(rows)} active models)")


def _signal_reload(station: str, part: str) -> None:
    """
    Asks app.py (port 8000) to drop its cached adapter for station/part.
    Fire-and-forget — failure is non-fatal.
    """
    try:
        import urllib.request
        import urllib.parse
        data = urllib.parse.urlencode({"station": station, "part": part}).encode()
        req  = urllib.request.Request(
            "http://localhost:8000/api/reload_model",
            data=data, method="POST"
        )
        urllib.request.urlopen(req, timeout=2)
    except Exception as e:
        logger.debug(f"reload_model signal failed (non-fatal): {e}")


def db_insert_inspection(d: dict) -> int:
    with get_conn() as conn:
        cur = conn.execute("""
            INSERT INTO inspections
            (timestamp, chamber_id, station, part, overall_status, detections,
             confidence_avg, total_detections, image_path, annotated_image_path,
             model_used, framework, anomaly_score, raw_scores)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            d["timestamp"],   d["chamber_id"], d["station"], d["part"],
            d["overall_status"], json.dumps(d["detections"]),
            d.get("confidence_avg", 0.0), d.get("total_detections", 0),
            d.get("image_path", ""),      d.get("annotated_image_path", ""),
            d.get("model_used", ""),      d.get("framework", "yolo"),
            d.get("anomaly_score"),       json.dumps(d.get("raw_scores", {})),
        ))
        conn.commit()
        return cur.lastrowid


def job_update(job_id: int, **kwargs) -> None:
    if not kwargs:
        return
    fields = ", ".join(f"{k}=?" for k in kwargs)
    with get_conn() as conn:
        conn.execute(
            f"UPDATE training_jobs SET {fields} WHERE id=?",
            (*kwargs.values(), job_id)
        )
        conn.commit()


init_db()
