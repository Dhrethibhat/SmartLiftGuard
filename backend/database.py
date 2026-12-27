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
    access_decision: Optional[str] = None,
    siren_status: Optional[str] = None,
    timestamp: Optional[str] = None,
    db_path: str = DB_PATH,
) -> None:
    """Persist one confirmed ID/exemption event row."""
    exempt_int = 1 if exempt else 0
    cls_lower = detected_class.lower()

    if access_decision is None:
        if cls_lower in ("lecturer_id", "lecturer", "blue_idcard", "badge_id", "badge", "batch", "hod_badge", "student_accompanied") or exempt_int:
            access_decision = "ALLOWED"
        else:
            access_decision = "NOT ALLOWED"

    if siren_status is None:
        siren_status = "NO SIREN" if access_decision == "ALLOWED" else "SIREN"

    detection_time = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if cls_lower in ("lecturer_id", "lecturer", "blue_idcard"):
        person_category = "lecturer"
        id_type = "lecturer_id"
        note = "AUTHORIZED"
    elif cls_lower in ("badge_id", "badge", "batch", "hod_badge"):
        person_category = "badge"
        id_type = "badge_id"
        note = "AUTHORIZED"
    elif cls_lower == "student_accompanied":
        person_category = "student"
        id_type = "student_id"
        note = "ACCOMPANIED"
    elif cls_lower == "no_id":
        person_category = "unknown"
        id_type = "no_id"
        note = "EXEMPT (WHEELCHAIR)" if exempt_int else "NO ID"
    elif exempt_int:
        person_category = "student"
        id_type = "student_id"
        note = "EXEMPT (WHEELCHAIR)"
    else:
        person_category = "student"
        id_type = "student_id"
        note = "DENIED"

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
                person_category,
                id_type,
                note,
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
        exempt_val = int(raw_exempt) if raw_exempt is not None else 0

        detected_class = (
            row["detected_class"]
            if ("detected_class" in keys and row["detected_class"])
            else (row["id_type"] or "student_id")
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
            "category": detected_class,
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
                SUM(CASE WHEN LOWER(COALESCE(detected_class, id_type, '')) IN ('lecturer_id', 'lecturer', 'blue_idcard') THEN 1 ELSE 0 END) AS lecturers,
                SUM(CASE WHEN LOWER(COALESCE(detected_class, id_type, '')) IN ('badge_id', 'badge', 'batch', 'hod_badge', 'white_badge') THEN 1 ELSE 0 END) AS badges,
                SUM(CASE WHEN LOWER(COALESCE(detected_class, id_type, '')) IN ('student_id', 'student', 'red_idcard', 'student_accompanied') THEN 1 ELSE 0 END) AS students,
                SUM(CASE WHEN LOWER(COALESCE(detected_class, id_type, '')) = 'no_id' THEN 1 ELSE 0 END) AS no_ids,
                SUM(CASE WHEN COALESCE(exempt, 0) = 1 AND access_decision = 'ALLOWED' THEN 1 ELSE 0 END) AS exemptions,
                SUM(CASE WHEN LOWER(COALESCE(detected_class, '')) = 'student_accompanied' THEN 1 ELSE 0 END) AS accompanied,
                SUM(CASE WHEN access_decision = 'ALLOWED' THEN 1 ELSE 0 END) AS allowed,
                SUM(CASE WHEN access_decision = 'NOT ALLOWED' THEN 1 ELSE 0 END) AS not_allowed
            FROM detections
            """
        )
        row = cursor.fetchone()
    finally:
        conn.close()

    total = int(row[0] or 0)
    lecturers = int(row[1] or 0)
    badges = int(row[2] or 0)
    students = int(row[3] or 0)
    no_ids = int(row[4] or 0)
    exemptions = int(row[5] or 0)
    accompanied = int(row[6] or 0)
    allowed = int(row[7] or 0)
    not_allowed = int(row[8] or 0)

    return {
        "total_detections": total,
        "lecturer_count": lecturers,
        "badge_count": badges,
        "student_count": students,
        "no_id_count": no_ids,
        "wheelchair_exemptions": exemptions,
        "accompanied_count": accompanied,
        "allowed": allowed,
        "not_allowed": not_allowed,
        "alerts_triggered": not_allowed,
        "siren_activations": not_allowed,
    }
