import sqlite3
from datetime import datetime
import os

DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "database",
    "smartlift.db"
)

def get_connection():
    return sqlite3.connect(DB_PATH)


def create_table():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_category TEXT,
            id_type TEXT,
            uniform_status TEXT,
            access_decision TEXT,
            siren_status TEXT,
            detection_time TEXT
        )
    """)

    conn.commit()
    conn.close()

    print("Database table created successfully!")


def save_detection(person_category, id_type,
                   uniform_status, access_decision,
                   siren_status):

    conn = get_connection()
    cursor = conn.cursor()

    detection_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO detections (
            person_category,
            id_type,
            uniform_status,
            access_decision,
            siren_status,
            detection_time
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        person_category,
        id_type,
        uniform_status,
        access_decision,
        siren_status,
        detection_time
    ))

    conn.commit()
    conn.close()


def get_all_detections():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM detections ORDER BY id DESC")
    records = cursor.fetchall()

    conn.close()
    return records