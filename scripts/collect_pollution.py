from src.pollution import fetch_pollution, parse_pollution
from src.database import get_supabase_client, save_observation_supabase

def collect_pollution():
    observation = parse_pollution(fetch_pollution())
    
    print("AQICN station:", observation["station_id"])
    print("AQICN timestamp:", observation["observed_at"])
    print("AQICN PM2.5 AQI:", observation["pm25_aqi"])
    
    client = get_supabase_client()
    save_observation_supabase(observation, client)
    
    print("Database request completed successfully")

if __name__ == "__main__":
    collect_pollution()
