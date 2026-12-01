import os
import requests

STATION_ID = 8294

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
