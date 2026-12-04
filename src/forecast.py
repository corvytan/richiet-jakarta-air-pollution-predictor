from src.weather import fetch_weather, normalize_weather
from src.features import prepare_tree_features, prepare_nn_features, preprocess_nn_features
from src.predict import load_model, predict_aqi, load_nn_artifacts, predict_nn_aqi

def run_forecast(model_name="lightgbm"): 
    weather_df = normalize_weather(fetch_weather())
    
    if model_name == "neural_network":
        model, imputer, scaler, target_scaler, metadata = load_nn_artifacts()

        X_raw = prepare_nn_features(weather_df)
        
        X_raw = X_raw.tail(7).copy()
        
        X_forecast = preprocess_nn_features(X_raw, imputer, scaler, metadata)

        return predict_nn_aqi(model, X_forecast, target_scaler)
        
    elif model_name in ("xgboost", "lightgbm"):
        model, features = load_model(model_name)
        
        df_tree = prepare_tree_features(weather_df, features)
        X_forecast = df_tree.tail(7).copy()
        
        return predict_aqi(model, X_forecast, features)
    
    else:
        raise ValueError(f"Unsupported model: {model_name}")
