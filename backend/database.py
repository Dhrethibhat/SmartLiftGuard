"""SQLite persistence and single-source-of-truth summary queries for SmartLiftGuard."""

from datetime import datetime
import os
import sqlite3
from typing import Any, Optional

from config import DB_PATH


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection to `db_path`."""
    return sqlite3.connect(db_path)


def create_table(db_path: str = DB_PATH) -> None:
    """Create the detections table and safely migrate new columns if missing."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_category TEXT,
                id_type TEXT,
                uniform_status TEXT,
                access_decision TEXT,
                siren_status TEXT,
                detection_time TEXT,
                detected_class TEXT,
                confidence REAL,
                source TEXT,
                exempt INTEGER DEFAULT 0
            )
        """)

        cursor.execute("PRAGMA table_info(detections)")
        existing_cols = {row[1] for row in cursor.fetchall()}

        migrations = {
            "detected_class": "TEXT",
            "confidence": "REAL",
            "source": "TEXT",
            "exempt": "INTEGER DEFAULT 0",
        }
        for col_name, col_type in migrations.items():
            if col_name not in existing_cols:
                cursor.execute(f"ALTER TABLE detections ADD COLUMN {col_name} {col_type}")

        conn.commit()
    finally:
        conn.close()

    print("Database table ready!")


def save_event(
    detected_class: str,
    confidence: float,
    source: str,
    exempt: int = 0,
    timestamp: Optional[str] = None,
    db_path: str = DB_PATH,
) -> None:
    """Persist one confirmed student/exemption event row."""
    exempt_int = 1 if exempt else 0
    access_decision = "ALLOWED" if exempt_int else "NOT ALLOWED"
    siren_status = "NO SIREN" if exempt_int else "SIREN"
    detection_time = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    id_type = "student_id" if detected_class.lower() in ("red_idcard", "student_id") else "uniform"
    uniform_status = "EXEMPT (WHEELCHAIR)" if exempt_int else "DETECTED"

    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO detections (
                person_category,
                id_type,
                uniform_status,
                access_decision,
                siren_status,
                detection_time,
                detected_class,
                confidence,
                source,
                exempt
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "student",
                id_type,
                uniform_status,
                access_decision,
                siren_status,
                detection_time,
                detected_class,
                round(float(confidence), 3),
                source,
                exempt_int,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_all_detections(db_path: str = DB_PATH) -> list[dict[str, Any]]:
    """Return all detection events ordered newest first."""
    conn = get_connection(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM detections ORDER BY id DESC")
        rows = cursor.fetchall()
    finally:
        conn.close()

    results: list[dict[str, Any]] = []
    for row in rows:
        keys = row.keys()
        access_decision = row["access_decision"] or "NOT ALLOWED"
        siren_status = row["siren_status"] or "NO SIREN"
        raw_exempt = row["exempt"] if "exempt" in keys else None
        if raw_exempt is None:
            exempt_val = 1 if access_decision == "ALLOWED" else 0
        else:
            exempt_val = int(raw_exempt)

        detected_class = (
            row["detected_class"]
            if ("detected_class" in keys and row["detected_class"])
            else (row["id_type"] or row["uniform_status"] or "student")
        )
        confidence = (
            round(float(row["confidence"]), 3)
            if ("confidence" in keys and row["confidence"] is not None)
            else None
        )
        source = row["source"] if ("source" in keys and row["source"]) else "legacy"

        results.append({
            "id": row["id"],
            "timestamp": row["detection_time"],
            "class": detected_class,
            "confidence": confidence,
            "source": source,
            "exempt": exempt_val,
            "access_decision": access_decision,
            "siren_status": siren_status,
        })

    return results


def get_summary_from_db(db_path: str = DB_PATH) -> dict[str, int]:
    """Compute all dashboard totals directly from the database."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN COALESCE(exempt, CASE WHEN access_decision = 'ALLOWED' THEN 1 ELSE 0 END) = 1 THEN 1 ELSE 0 END) AS exemptions,
                SUM(CASE WHEN COALESCE(exempt, CASE WHEN access_decision = 'ALLOWED' THEN 1 ELSE 0 END) = 0 AND access_decision = 'NOT ALLOWED' THEN 1 ELSE 0 END) AS alerts,
                SUM(CASE WHEN access_decision = 'ALLOWED' THEN 1 ELSE 0 END) AS allowed,
                SUM(CASE WHEN access_decision = 'NOT ALLOWED' THEN 1 ELSE 0 END) AS not_allowed
            FROM detections
            """
        )
        row = cursor.fetchone()
    finally:
        conn.close()

    total = int(row[0] or 0)
    exemptions = int(row[1] or 0)
    alerts = int(row[2] or 0)
    allowed = int(row[3] or 0)
    not_allowed = int(row[4] or 0)

    return {
        "students_detected": total,
        "alerts_triggered": alerts,
        "wheelchair_exemptions": exemptions,
        "total_detections": total,
        "allowed": allowed,
        "not_allowed": not_allowed,
        "siren_activations": alerts,
    }
