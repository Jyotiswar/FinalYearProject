"""Polygon-first SOC inference using farm inputs and spatial reference evidence."""
from __future__ import annotations

import pandas as pd
from .geo import polygon_area_ha, polygon_centroid_latlon, polygon_perimeter_km
from .neighbor_features import build_neighbor_features

SOC_TARGET = "SOC_Stock_0_30cm_tC_ha"


def polygon_shape_features(polygon: dict) -> dict:
    from shapely.geometry import shape
    geometry = shape(polygon)
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("Farm polygon is empty or invalid")
    area_ha = polygon_area_ha(polygon)
    perimeter_km = polygon_perimeter_km(polygon)
    area_m2 = area_ha * 10000.0
    perimeter_m = perimeter_km * 1000.0
    compactness = (
        4.0 * 3.141592653589793 * area_m2 / (perimeter_m ** 2)
        if perimeter_m > 0 else None
    )
    lat, lon = polygon_centroid_latlon(polygon)
    return {
        "polygon_area_ha": area_ha,
        "polygon_perimeter_km": perimeter_km,
        "polygon_compactness": compactness,
        "centroid_latitude": lat,
        "centroid_longitude": lon,
    }


def prepare_new_polygon_features(
    polygon: dict,
    owner_features: dict,
    satellite_features: dict,
    observed: pd.DataFrame,
    target: str = SOC_TARGET,
    farm_id: str | None = None,
    radius_km: float = 50.0,
    max_neighbors: int = 10,
    neighbor_power: float = 2.0,
):
    """Construct CatBoost inputs plus separately retained polygon evidence.

    The polygon's area/perimeter/compactness are retained in the MRV result.
    The current training CSV has point records, not labelled farm polygons, so
    polygon area is used for whole-farm stock conversion rather than falsely
    added as a learned SOC-density feature.
    """
    shape_features = polygon_shape_features(polygon)
    row = dict(owner_features or {})
    row.update(satellite_features or {})
    row["Latitude"] = shape_features["centroid_latitude"]
    row["Longitude"] = shape_features["centroid_longitude"]

    neighbors = build_neighbor_features(
        shape_features["centroid_latitude"],
        shape_features["centroid_longitude"],
        observed,
        target,
        radius_km=radius_km,
        max_neighbors=max_neighbors,
        power=neighbor_power,
        latitude_col="Latitude",
        longitude_col="Longitude",
        exclude_farm_id=farm_id,
        farm_id_col="Farm_ID",
    )
    row.update(neighbors)
    return pd.DataFrame([row]), shape_features, neighbors


def predict_new_polygon(model, polygon, owner_features, satellite_features, observed, farm_id=None):
    X, polygon_features, neighbor_evidence = prepare_new_polygon_features(
        polygon,
        owner_features,
        satellite_features,
        observed,
        farm_id=farm_id,
        radius_km=float(model.metadata.get("neighbor_radius_km", 50.0)),
        max_neighbors=int(model.metadata.get("neighbor_max_count", 10)),
        neighbor_power=float(model.metadata.get("neighbor_distance_weight_power", 2.0)),
    )
    X = X.reindex(columns=model.feature_columns)
    for column in model.categorical_columns:
        if column in X.columns:
            X[column] = X[column].fillna("Missing").astype(str)

    prediction = float(model.predict(X)[0])
    model_uses_neighbors = all(
        column in model.feature_columns
        for column in (
            "neighbor_count",
            "neighbor_soc_weighted_mean",
            "nearest_distance_km",
        )
    )
    return {
        "soc_prediction_tC_ha": prediction,
        "soc_target": model.metadata.get("target", "unknown"),
        "soc_depth_cm": model.metadata.get("depth_cm"),
        **polygon_features,
        "neighbor_evidence": neighbor_evidence,
        "spatial_neighbor_features_used_by_model": model_uses_neighbors,
        "spatial_reference": "polygon centroid used only for proximity calculations; polygon retained as primary land unit",
    }
