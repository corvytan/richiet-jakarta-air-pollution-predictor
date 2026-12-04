from src.pollution import fetch_pollution, parse_pollution
from src.database import get_supabase_client, save_observation_supabase

def collect_pollution():
    observation = parse_pollution(fetch_pollution())
    
    client = get_supabase_client()
    save_observation_supabase(observation, client)

    print(
        f"Observation completed: "
        f"station={observation['station_id']}, "
        f"observed_at={observation['observed_at']}"
    )

if __name__ == "__main__":
    collect_pollution()
