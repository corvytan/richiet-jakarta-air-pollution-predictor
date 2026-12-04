import pandas as pd
import numpy as np

def prepare_tree_features(weather_df, feature_cols):
    df = weather_df.copy().sort_index()

    assert isinstance(df.index, pd.DatetimeIndex)
    assert not df.index.has_duplicates

    # Generate calendar features
    df["day_of_week"] = df.index.dayofweek
    df["day_of_month"] = df.index.day
    df["month"] = df.index.month
    df["year"] = df.index.year

    # Ensure required features exist
    missing_cols = set(feature_cols) - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing features: {missing_cols}")

    return df.loc[:, feature_cols].astype("float64")

def prepare_nn_features(weather_df):
    df = weather_df.copy().sort_index()
    
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Weather index must be a DatetimeIndex")
    
    if df.index.has_duplicates:
        raise ValueError("Duplicate weather dates")
    
    expected_dates = pd.date_range(
        start=df.index.min(),
        periods=len(df),
        freq="D"
    )
    
    if not df.index.equals(expected_dates):
        raise ValueError("Weather dates must be consecutive")
        
    # Generate calendar features
    df.loc[:, 'day_of_week'] = df.index.dayofweek
    df.loc[:, 'day_of_month'] = df.index.day
    df.loc[:,'month'] = df.index.month
    df.loc[:,'year'] = df.index.year

    # Generate weather interaction features
    df['temp_avg_precip'] = df['temp_avg'] * df['precip']
    df['temp_avg_wind_speed'] = df['temp_avg'] * df['wind_speed']
    df['temp_avg_pres'] = df['temp_avg'] * df['pres']

    df['temp_min_precip'] = df['temp_min'] * df['precip']
    df['temp_min_wind_speed'] = df['temp_min'] * df['wind_speed']
    df['temp_min_pres'] = df['temp_min'] * df['pres']
    
    df['temp_max_precip'] = df['temp_max'] * df['precip']
    df['temp_max_wind_speed'] = df['temp_max'] * df['wind_speed']
    df['temp_max_pres'] = df['temp_max'] * df['pres']
    
    df['wind_speed_pres'] = df['wind_speed'] * df['pres']
    df['wind_speed_precip'] = df['wind_speed'] * df['precip']
    df['pres_precip'] = df['pres'] * df['precip']
    
    # Generate cyclical date features
    df.loc[:, 'week_sin'] = np.sin(2 * np.pi * df['day_of_week']/7)
    df.loc[:, 'week_cos'] = np.cos(2 * np.pi * df['day_of_week']/7)
    
    df.loc[:, 'month_sin'] = np.sin(2 * np.pi * df['month']/12)
    df.loc[:, 'month_cos'] = np.cos(2 * np.pi * df['month']/12)
    
    df.loc[:, 'day_sin'] = np.sin(2 * np.pi * df['day_of_month']/31)
    df.loc[:, 'day_cos'] = np.cos(2 * np.pi * df['day_of_month']/31)
    
    # Generate lagged and rolling features
    df['temp_range'] = df['temp_max'] - df['temp_min']
    df['dp1'] = df['pres'].diff(1)
    df['dp3'] = df['pres'].diff(3)
    
    p_lag1 = df['precip'].shift(1)
    
    df['rain_any_1d'] = np.where(p_lag1.isna(), np.nan, (p_lag1 > 0).astype('float'))
    df['rain_sum_3d'] = p_lag1.rolling(3, min_periods=3).sum()
    df['rain_sum_7d'] = p_lag1.rolling(7, min_periods=7).sum()
    
    df['ws2'] = df['wind_speed']**2
    df['ws_dtr'] = df['wind_speed'] * df['temp_range']
    df['ws_pres'] = df['wind_speed'] * df['pres']

    # Return the unscaled engineered DataFrame
    return df

def preprocess_nn_features(X_raw, imputer, scaler, metadata):
    raw_cols = metadata["raw_features"]
    X = X_raw.loc[:, raw_cols].copy()

    X = pd.DataFrame(
        imputer.transform(X),
        columns=raw_cols,
        index=X.index
    )

    X["precip_log"] = np.log1p(X["precip"])
    X.drop(columns=["precip"], inplace=True)
    X["year"] -= 2020
    X.drop(columns=['day_of_week', 'day_of_month', 'month'], inplace=True)

    scale_cols = metadata["scale_cols"]
    processed_cols = metadata["processed_features"]
    
    X[scale_cols] = scaler.transform(X[scale_cols])
    X = X.loc[:, processed_cols]

    if X.isna().any().any():
        raise ValueError("Neural network inputs contains NaN")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Neural network inputs contains invalid values")

    return X.astype("float64")

