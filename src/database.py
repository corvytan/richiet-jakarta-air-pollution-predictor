import os
from supabase import create_client

def get_supabase_client():
    return create_client(os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_KEY"))

def save_observation_supabase(observation, client):
    record = {
        "station_id": observation["station_id"],
        "observed_at": observation["observed_at"],
        "pm25_aqi": observation["pm25_aqi"]
    }
  
    response = client.table("pollution_observations").upsert(
                   record,
                   on_conflict = "station_id, observed_at",
                   ignore_duplicates = True
               ).execute()

    return response
