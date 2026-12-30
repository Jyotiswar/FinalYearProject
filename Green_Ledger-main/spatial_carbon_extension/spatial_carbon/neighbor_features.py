"""Spatial-neighbour features for farm-level SOC modelling.

This module computes features from nearby reference samples. It does not use
neighbour SOC values from the query row itself when ``exclude_self=True``.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

NEIGHBOR_FEATURE_COLUMNS = [
    "neighbor_count",
    "nearest_distance_km",
    "neighbor_soc_weighted_mean",
    "neighbor_soc_mean",
    "neighbor_soc_std",
    "neighbor_soc_min",
    "neighbor_soc_max",
]


def empty_neighbor_features() -> Dict[str, float]:
    """Return a consistent set of missing-neighbour values."""
    return {
        "neighbor_count": 0,
        "nearest_distance_km": np.nan,
        "neighbor_soc_weighted_mean": np.nan,
        "neighbor_soc_mean": np.nan,
        "neighbor_soc_std": np.nan,
        "neighbor_soc_min": np.nan,
        "neighbor_soc_max": np.nan,
    }


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two latitude/longitude points."""
    earth_radius_km = 6371.0088
    p1, p2 = np.radians(float(lat1)), np.radians(float(lat2))
    dlat = np.radians(float(lat2) - float(lat1))
    dlon = np.radians(float(lon2) - float(lon1))
    a = np.sin(dlat / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * earth_radius_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def _one_query(
    query_row: pd.Series,
    reference_df: pd.DataFrame,
    target_col: str,
    radius_km: float,
    max_neighbors: int,
    power: float,
    latitude_col: str,
    longitude_col: str,
    farm_id_col: str,
    exclude_self: bool,
) -> Dict[str, float]:
    required = [latitude_col, longitude_col, target_col]
    if any(col not in reference_df.columns for col in required):
        raise ValueError(f"Reference data must contain columns: {required}")

    qlat = pd.to_numeric(pd.Series([query_row.get(latitude_col)]), errors="coerce").iloc[0]
    qlon = pd.to_numeric(pd.Series([query_row.get(longitude_col)]), errors="coerce").iloc[0]
    if pd.isna(qlat) or pd.isna(qlon):
        return empty_neighbor_features()

    refs = reference_df.copy()
    refs[latitude_col] = pd.to_numeric(refs[latitude_col], errors="coerce")
    refs[longitude_col] = pd.to_numeric(refs[longitude_col], errors="coerce")
    refs[target_col] = pd.to_numeric(refs[target_col], errors="coerce")
    refs = refs.dropna(subset=[latitude_col, longitude_col, target_col])

    if exclude_self and farm_id_col in refs.columns and farm_id_col in query_row.index:
        query_id = query_row.get(farm_id_col)
        if pd.notna(query_id):
            refs = refs[refs[farm_id_col].astype(str) != str(query_id)]

    if refs.empty:
        return empty_neighbor_features()

    distances = np.array(
        [haversine_km(qlat, qlon, lat, lon)
         for lat, lon in zip(refs[latitude_col], refs[longitude_col])],
        dtype=float,
    )
    refs = refs.assign(_distance_km=distances)
    refs = refs.loc[refs["_distance_km"] <= float(radius_km)]
    refs = refs.sort_values("_distance_km").head(int(max_neighbors))

    if refs.empty:
        return empty_neighbor_features()

    values = refs[target_col].astype(float).to_numpy()
    distances = refs["_distance_km"].astype(float).to_numpy()
    weights = 1.0 / np.maximum(distances, 0.1) ** float(power)
    return {
        "neighbor_count": int(len(refs)),
        "nearest_distance_km": float(distances.min()),
        "neighbor_soc_weighted_mean": float(np.average(values, weights=weights)),
        "neighbor_soc_mean": float(values.mean()),
        "neighbor_soc_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "neighbor_soc_min": float(values.min()),
        "neighbor_soc_max": float(values.max()),
    }


def add_spatial_features(
    query_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    target_col: str,
    radius_km: float = 50.0,
    max_neighbors: int = 10,
    power: float = 2.0,
    latitude_col: str = "Latitude",
    longitude_col: str = "Longitude",
    farm_id_col: str = "Farm_ID",
    exclude_self: bool = False,
) -> pd.DataFrame:
    """Return a copy of query_df with spatial-neighbour SOC features appended."""
    if radius_km <= 0:
        raise ValueError("radius_km must be greater than zero")
    if max_neighbors < 1:
        raise ValueError("max_neighbors must be at least one")
    if power < 0:
        raise ValueError("power cannot be negative")
    if not isinstance(query_df, pd.DataFrame) or not isinstance(reference_df, pd.DataFrame):
        raise TypeError("query_df and reference_df must be pandas DataFrames")
    if target_col not in reference_df.columns:
        raise ValueError(f"target_col '{target_col}' is missing from reference_df")

    result = query_df.copy()
    feature_rows = [
        _one_query(
            row, reference_df, target_col, radius_km, max_neighbors, power,
            latitude_col, longitude_col, farm_id_col, exclude_self,
        )
        for _, row in result.iterrows()
    ]
    features = pd.DataFrame(feature_rows, index=result.index, columns=NEIGHBOR_FEATURE_COLUMNS)
    for column in NEIGHBOR_FEATURE_COLUMNS:
        result[column] = features[column]
    return result
