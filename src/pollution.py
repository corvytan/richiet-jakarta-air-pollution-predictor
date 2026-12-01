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
