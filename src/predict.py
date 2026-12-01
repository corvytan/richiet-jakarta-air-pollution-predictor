import numpy as np
import pandas as pd
import xgboost as xgb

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
