
import sqlite3
import json
from pathlib import Path

import os
import json
import sqlite3
from pathlib import Path

DATABASE_URL = os.getenv("DA3_DATABASE_URL")
DB_PATH = Path(__file__).resolve().parent / "air_quality.db"


def get_connection():
    if DATABASE_URL:
        import psycopg2

        print("DA3: Connecting to Neon PostgreSQL", flush=True)

        return psycopg2.connect(
            DATABASE_URL,
            sslmode="require"
        )

    print("DA3: Using local SQLite", flush=True)

    return sqlite3.connect(DB_PATH)
def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inputs TEXT NOT NULL,
                pm25 REAL NOT NULL,
                aqi REAL NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_prediction(inputs, pm25, aqi):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO predictions (inputs, pm25, aqi)
            VALUES (?, ?, ?)
        """, (
            json.dumps(inputs),
            float(pm25),
            float(aqi)
        ))