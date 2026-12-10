import os
import json
import sqlite3
from pathlib import Path

DATABASE_URL = os.getenv("DA3_DATABASE_URL")
DB_PATH = Path(__file__).resolve().parent / "air_quality.db"


def get_connection():
    if DATABASE_URL:
        import psycopg2

        return psycopg2.connect(
            DATABASE_URL,
            sslmode="require"
        )

    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_connection()

    try:
        cursor = conn.cursor()

        id_type = (
            "SERIAL PRIMARY KEY"
            if DATABASE_URL
            else "INTEGER PRIMARY KEY AUTOINCREMENT"
        )

        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS predictions (
                id {id_type},
                inputs TEXT NOT NULL,
                pm25 REAL NOT NULL,
                aqi REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()

    finally:
        conn.close()


def save_prediction(inputs, pm25, aqi=None):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        p = "%s" if DATABASE_URL else "?"

        cursor.execute(f"""
            INSERT INTO predictions (inputs, pm25, aqi)
            VALUES ({p}, {p}, {p})
        """, (
            json.dumps(inputs),
            float(pm25),
            float(aqi) if aqi is not None else None
        ))

        conn.commit()

    finally:
        conn.close()