from src.weather import fetch_weather, normalize_weather
from src.features import prepare_tree_features
from src.predict import load_model, predict_aqi


def run_forecast(model_name="lightgbm"): 
    model, features = load_model(model_name)
    
    weather_df = normalize_weather(fetch_weather())
    df_tree = prepare_tree_features(weather_df, features)
    X_forecast = df_tree.tail(7).copy()
    
    predictions = predict_aqi(model, X_forecast, features)

    if len(predictions) != 7:
        raise ValueError(f"Expected 7 forecast days, got {len(predictions)}")
    
    return predictions
