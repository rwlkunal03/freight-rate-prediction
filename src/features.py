"""Cleaning + feature engineering shared by training and prediction."""
from __future__ import annotations
import numpy as np
import pandas as pd

EQUIP = ["Dry Van", "Reefer", "Flatbed"]
COORD = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def haversine(df: pd.DataFrame) -> np.ndarray:
    a, b, c, e = (np.radians(df[x]) for x in COORD)
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((e - b) / 2) ** 2
    return 3959 * 2 * np.arcsin(np.sqrt(h))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data-quality issues. Missing values are left as NaN (handled natively by the model)."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    # Negative weights are sign errors (|w| matches the real distribution, 5k-47.5k lb)
    out["weight"] = out["weight"].abs()
    return out


def build_features(df: pd.DataFrame, daily_market: pd.Series | None = None) -> pd.DataFrame:
    df = clean(df)
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["weight"] = df["weight"]
    X["weight_missing"] = df["weight"].isna().astype(int)
    X["market_index"] = df["market_index"]
    X["market_missing"] = df["market_index"].isna().astype(int)
    # daily mean market index from the *same file's* dates (uses features only, no labels)
    if daily_market is not None:
        dm = df["date"].map(daily_market)
        X["market_daily"] = dm
        X["market_index"] = X["market_index"].fillna(dm)
    X["quote_signal"] = df["quote_signal"]
    X["quote_x_distance"] = df["quote_signal"] * df["distance"]
    for i, e in enumerate(EQUIP):
        X[f"eq_{e}"] = (df["equipment"] == e).astype(int)
    for c in COORD:
        X[c] = df[c]
    hv = haversine(df)
    X["haversine"] = hv
    X["dist_ratio"] = df["distance"] / hv
    X["dlat"] = df["delivery_lat"] - df["pickup_lat"]
    X["dlon"] = df["delivery_lon"] - df["pickup_lon"]
    X["dow"] = df["date"].dt.dayofweek
    return X
