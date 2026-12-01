import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import json
from pathlib import Path

def load_model(model_name, model_dir="models"):
    model_dir = Path(model_dir)

    # Load model metadata
    with open(model_dir / "metadata.json", "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Load the selected model
    if model_name == "xgboost":
        loaded_model = xgb.Booster()
        loaded_model.load_model(str(model_dir / "xgboost.json"))

    elif model_name == "lightgbm":
        loaded_model = joblib.load(model_dir / "lightgbm.joblib")

    else:
        raise ValueError(f"Invalid model name: {model_name}")

    return loaded_model, metadata["features"]
    

def predict_aqi(model, X_forecast, expected_features):
    # Check that the feature names and order match
    if X_forecast.columns.tolist() != expected_features:
        raise ValueError("Forecast features do not match training features")

    if X_forecast.columns.tolist() != expected_features:
        raise ValueError("Forecast features do not match training features")

    if isinstance(model, xgb.Booster):
        dforecast = xgb.DMatrix(X_forecast, feature_names=X_forecast.columns.tolist())
        try:
            best_iteration = model.best_iteration
            predictions = model.predict(
                dforecast,
                iteration_range=(0, best_iteration + 1)
            )
        except AttributeError:
            predictions = model.predict(dforecast)

    else:
        predictions = model.predict(X_forecast)

    forecast = pd.DataFrame({"pm25_aqi": predictions}, index = X_forecast.index)
    forecast.index.name = "date"

    if not np.isfinite(predictions).all():
        raise ValueError("Model produced invalid predictions")

    return forecast
