"""
SQLite logging module for the Guardrail System.
Logs every request with: timestamp, input/output text (redacted),
verdicts, violations, latency, and model used.
"""

import sqlite3
import json
import os
import threading
from datetime import datetime, timezone
from typing import Optional

DB_PATH = os.environ.get("GUARDRAIL_DB_PATH", os.path.join(os.path.dirname(__file__), "..", "guardrail_logs.db"))

_local = threading.local()


def _get_connection() -> sqlite3.Connection:
    """Return a thread-local SQLite connection."""
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _local.conn.row_factory = sqlite3.Row
        _init_db(_local.conn)
    return _local.conn


def _init_db(conn: sqlite3.Connection) -> None:
    """Create the logs table if it doesn't exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS request_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            input_text TEXT,
            output_text TEXT,
            input_verdict TEXT NOT NULL,
            output_verdict TEXT,
            violations TEXT,
            latency_ms REAL,
            model_used TEXT
        )
    """)
    conn.commit()


def log_request(
    input_text: str,
    output_text: Optional[str],
    input_verdict: str,
    output_verdict: Optional[str],
    violations: list[str],
    latency_ms: float,
    model_used: Optional[str] = None,
) -> int:
    """
    Insert a log row and return the new row id.
    """
    conn = _get_connection()
    cur = conn.execute(
        """
        INSERT INTO request_logs
            (timestamp, input_text, output_text, input_verdict,
             output_verdict, violations, latency_ms, model_used)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            input_text,
            output_text,
            input_verdict,
            output_verdict,
            json.dumps(violations),
            round(latency_ms, 2),
            model_used,
        ),
    )
    conn.commit()
    return cur.lastrowid  # type: ignore[return-value]


def get_recent_flagged(limit: int = 50) -> list[dict]:
    """
    Return the most recent N rows that have at least one violation.
    """
    conn = _get_connection()
    rows = conn.execute(
        """
        SELECT * FROM request_logs
        WHERE input_verdict = 'fail' OR output_verdict = 'fail'
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_all_logs(limit: int = 200) -> list[dict]:
    """Return the most recent N logs regardless of verdict."""
    conn = _get_connection()
    rows = conn.execute(
        "SELECT * FROM request_logs ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_stats() -> dict:
    """
    Compute aggregate stats:
      - total requests
      - input pass/fail counts & rates
      - output pass/fail counts & rates
      - top violation categories
      - average latency
    """
    conn = _get_connection()

    total = conn.execute("SELECT COUNT(*) AS c FROM request_logs").fetchone()["c"]
    if total == 0:
        return {
            "total_requests": 0,
            "input_pass_rate": 0.0,
            "input_fail_rate": 0.0,
            "output_pass_rate": 0.0,
            "output_fail_rate": 0.0,
            "avg_latency_ms": 0.0,
            "top_violations": {},
        }

    input_pass = conn.execute(
        "SELECT COUNT(*) AS c FROM request_logs WHERE input_verdict = 'pass'"
    ).fetchone()["c"]
    input_fail = conn.execute(
        "SELECT COUNT(*) AS c FROM request_logs WHERE input_verdict = 'fail'"
    ).fetchone()["c"]

    output_pass = conn.execute(
        "SELECT COUNT(*) AS c FROM request_logs WHERE output_verdict = 'pass'"
    ).fetchone()["c"]
    output_fail = conn.execute(
        "SELECT COUNT(*) AS c FROM request_logs WHERE output_verdict = 'fail'"
    ).fetchone()["c"]

    avg_lat = conn.execute(
        "SELECT AVG(latency_ms) AS a FROM request_logs"
    ).fetchone()["a"] or 0.0

    # Aggregate violation categories
    rows = conn.execute("SELECT violations FROM request_logs WHERE violations != '[]'").fetchall()
    category_counts: dict[str, int] = {}
    for row in rows:
        try:
            viols = json.loads(row["violations"])
        except (json.JSONDecodeError, TypeError):
            continue
        for v in viols:
            category_counts[v] = category_counts.get(v, 0) + 1

    # Sort descending
    top_violations = dict(sorted(category_counts.items(), key=lambda x: x[1], reverse=True)[:10])

    return {
        "total_requests": total,
        "input_pass_rate": round(input_pass / total, 4) if total else 0.0,
        "input_fail_rate": round(input_fail / total, 4) if total else 0.0,
        "output_pass_rate": round(output_pass / max(output_pass + output_fail, 1), 4),
        "output_fail_rate": round(output_fail / max(output_pass + output_fail, 1), 4),
        "avg_latency_ms": round(avg_lat, 2),
        "top_violations": top_violations,
    }


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    if isinstance(d.get("violations"), str):
        try:
            d["violations"] = json.loads(d["violations"])
        except (json.JSONDecodeError, TypeError):
            d["violations"] = []
    return d
