import os
import requests
import sqlite3
from datetime import datetime, timezone

STATION_ID = 8294

def save_observation(observation, db_path):
    with sqlite3.connect(db_path) as conn:
        collected_at = datetime.now(timezone.utc).isoformat()
        
        cursor = conn.execute("""
            INSERT INTO observations (station_id, observed_at, pm25_aqi, collected_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (station_id, observed_at) DO NOTHING;
        """, (observation["station_id"], observation["observed_at"], observation["pm25_aqi"], collected_at))

        return cursor.rowcount == 1

def init_database(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                station_id INTEGER NOT NULL,
                observed_at TEXT NOT NULL,
                pm25_aqi REAL NOT NULL,
                collected_at TEXT NOT NULL,
                PRIMARY KEY (station_id, observed_at)
            )
        """)

def fetch_pollution():
    token = os.environ.get("AQICN_API_TOKEN")

    if not token:
        raise ValueError("AQICN_API_TOKEN is missing")

    url = f"https://api.waqi.info/feed/@{STATION_ID}/"

    response = requests.get(
        url,
        params={"token": token},
        timeout=15
    )

    response.raise_for_status()

    return response.json()

def parse_pollution(data):
    if data.get("status") != "ok":
        raise ValueError("AQICN request failed")

    station = data["data"]

    if station["idx"] != 8294:
        raise ValueError("Unexpected monitoring station")

    pm25 = station.get("iaqi", {}).get("pm25", {}).get("v")

    if pm25 is None:
        raise ValueError("PM2.5 AQI unavailable")

    return {
        "station_id": station["idx"],
        "observed_at": station["time"]["iso"],
        "pm25_aqi": float(pm25)
    }
