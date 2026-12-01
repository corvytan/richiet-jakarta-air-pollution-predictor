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
