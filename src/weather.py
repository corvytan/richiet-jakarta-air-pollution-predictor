import openmeteo_requests
import requests_cache
from retry_requests import retry
import pandas as pd

def fetch_weather():
    # Setup the Open-Meteo API client with cache and retry on error
    cache_session = requests_cache.CachedSession('.cache', expire_after = 3600)
    retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
    openmeteo = openmeteo_requests.Client(session = retry_session)

    # Make sure all required weather variables are listed here
    # The order of variables in hourly or daily is important to assign them correctly below
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": -6.1833,
        "longitude": 106.8333,
        "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "pressure_msl_mean", "temperature_2m_mean", "wind_speed_10m_mean"],
        "timezone": "Asia/Jakarta",
        "forecast_days": 7,
        # Past data for precipitation lag and rolling features
        "past_days": 7,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    responses = openmeteo.weather_api(url, params=params)

    # Process first location. Add a for-loop for multiple locations or weather models
    response = responses[0]

    # Process daily data. The order of variables needs to be the same as requested.
    daily = response.Daily()
    daily_temperature_2m_max = daily.Variables(0).ValuesAsNumpy()
    daily_temperature_2m_min = daily.Variables(1).ValuesAsNumpy()
    daily_precipitation_sum = daily.Variables(2).ValuesAsNumpy()
    daily_pressure_msl_mean = daily.Variables(3).ValuesAsNumpy()
    daily_temperature_2m_mean = daily.Variables(4).ValuesAsNumpy()
    daily_wind_speed_10m_mean = daily.Variables(5).ValuesAsNumpy()

    utc_offset = pd.Timedelta(seconds=response.UtcOffsetSeconds())

    daily_data = {
        "date": pd.date_range(
            start=pd.to_datetime(
                daily.Time(), unit="s", utc=True
            ) + utc_offset,
            end=pd.to_datetime(
                daily.TimeEnd(), unit="s", utc=True
            ) + utc_offset,
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive="left"
        )
    }

    daily_data["temperature_2m_max"] = daily_temperature_2m_max
    daily_data["temperature_2m_min"] = daily_temperature_2m_min
    daily_data["precipitation_sum"] = daily_precipitation_sum
    daily_data["pressure_msl_mean"] = daily_pressure_msl_mean
    daily_data["temperature_2m_mean"] = daily_temperature_2m_mean
    daily_data["wind_speed_10m_mean"] = daily_wind_speed_10m_mean

    return pd.DataFrame(data = daily_data)

def normalize_weather(weather_df):
    df = weather_df.copy()
    
    df.rename(columns={'temperature_2m_max': 'temp_max',
                       'temperature_2m_min': 'temp_min',
                       'precipitation_sum': 'precip',
                       'pressure_msl_mean': 'pres',
                       'temperature_2m_mean': 'temp_avg',
                       'wind_speed_10m_mean': 'wind_speed'}, inplace=True)

    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.set_index('date').sort_index()

    required_cols = [
        "temp_avg", "temp_min", "temp_max",
        "precip", "wind_speed", "pres"
    ]

    missing = set(required_cols) - set(df.columns)

    if missing:
        raise ValueError(f"Missing weather columns: {missing}")
    
    return df
