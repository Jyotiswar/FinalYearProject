"""Dashboard adapter for polygon + neighbour evidence + CatBoost SOC MRV."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spatial_carbon.model import SpatialSOCModel
from spatial_carbon.geo import polygon_area_ha, polygon_centroid_latlon, polygon_perimeter_km
from spatial_carbon.neighbor_features import build_neighbor_features

EXPECTED_TARGET = "SOC_Stock_0_30cm_tC_ha"
BASE_FEATURES = [
    "Latitude", "Longitude", "Crop",
    "Nitrogen - High", "Nitrogen - Medium", "Nitrogen - Low",
    "Phosphorous - High", "Phosphorous - Medium", "Phosphorous - Low",
    "Potassium - High", "Potassium - Medium", "Potassium - Low",
    "pH - Acidic", "pH - Neutral", "pH - Alkaline",
    "Irrigation_Type", "Fertilizer_Used(tons)", "Pesticide_Used(kg)",
    "Yield(tons)", "Soil_Type", "Season", "Water_Usage(cubic meters)",
]


def _to_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _canonical_hash(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalise_farm(farm: dict) -> dict:
    if farm.get("type") == "Feature":
        merged = dict(farm.get("properties") or {})
        merged["geometry"] = farm.get("geometry")
        merged["feature_type"] = "Feature"
        return merged
    return dict(farm)


def _load_reference_soc(csv_path: Path) -> tuple[pd.DataFrame, str]:
    """Load reference SOC points and standardise the target to 0–30 cm."""
    if not csv_path.exists():
        return pd.DataFrame(columns=["Farm_ID", "Latitude", "Longitude", EXPECTED_TARGET]), "unavailable"

    df = pd.read_csv(csv_path)
    needed = {"Latitude", "Longitude", "SOC(%)", "Bulk_Density(g/cm³)", "Depth(cm)", "Coarse_Fragment(%)"}
    if not needed.issubset(df.columns):
        return pd.DataFrame(columns=["Farm_ID", "Latitude", "Longitude", EXPECTED_TARGET]), "schema_incomplete"

    for column in ["Latitude", "Longitude", "SOC(%)", "Bulk_Density(g/cm³)", "Depth(cm)", "Coarse_Fragment(%)"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Standardised 0–30 cm stock calculation (tC/ha). Do not extrapolate
    # shallower samples to a deeper soil layer.
    df = df.dropna(subset=["Depth(cm)"]).copy()
    df = df[df["Depth(cm)"] >= 30.0].copy()
    df[EXPECTED_TARGET] = (
        df["SOC(%)"]
        * df["Bulk_Density(g/cm³)"]
        * 30.0
        * 0.1
        * (1.0 - df["Coarse_Fragment(%)"] / 100.0)
    )
    df = df.dropna(subset=["Latitude", "Longitude", EXPECTED_TARGET]).copy()

    location_type = (
        df["Location Type"].astype(str).str.upper().unique().tolist()
        if "Location Type" in df.columns else []
    )
    quality = "approximate_locality_coordinates" if any(
        "APPROX" in value for value in location_type
    ) else "dataset_coordinates_unverified"
    return df, quality


def _prepare_owner_row(owner_features: dict, latitude: float, longitude: float) -> dict:
    row = dict(owner_features or {})
    # A registered polygon's centroid supersedes any approximate locality point.
    row["Latitude"] = latitude
    row["Longitude"] = longitude
    categorical = {"Crop", "Irrigation_Type", "Soil_Type", "Season"}
    for column in BASE_FEATURES:
        row.setdefault(column, None)
        if column not in categorical and row.get(column) is not None:
            value = str(row[column]).replace("%", "").strip()
            try:
                row[column] = float(value)
            except (TypeError, ValueError):
                row[column] = None
        elif column in categorical and row.get(column) is not None:
            row[column] = str(row[column])
    return row


def _predict(model: SpatialSOCModel, row: dict) -> tuple[float, bool]:
    feature_columns = list(model.feature_columns)
    frame = pd.DataFrame([row]).reindex(columns=feature_columns)
    for column in model.categorical_columns:
        if column in frame.columns:
            frame[column] = frame[column].fillna("Missing").astype(str)
    prediction = float(model.predict(frame)[0])
    neighbour_columns = {
        "neighbor_count", "neighbor_soc_weighted_mean", "nearest_distance_km"
    }
    model_uses_neighbours = neighbour_columns.issubset(set(feature_columns))
    return prediction, model_uses_neighbours


def _polygon_metrics(geometry: dict | None) -> dict:
    if not geometry:
        return {
            "polygon_available": False,
            "polygon_area_ha": None,
            "polygon_perimeter_km": None,
            "polygon_compactness": None,
            "centroid_latitude": None,
            "centroid_longitude": None,
        }
    from shapely.geometry import shape
    geom = shape(geometry)
    if geom.is_empty or not geom.is_valid:
        raise ValueError("Farm polygon is empty or invalid")
    area_ha = polygon_area_ha(geometry)
    perimeter_km = polygon_perimeter_km(geometry)
    area_m2 = area_ha * 10000.0
    perimeter_m = perimeter_km * 1000.0
    compactness = (
        4.0 * np.pi * area_m2 / (perimeter_m ** 2)
        if perimeter_m > 0 else None
    )
    latitude, longitude = polygon_centroid_latlon(geometry)
    return {
        "polygon_available": True,
        "polygon_area_ha": float(area_ha),
        "polygon_perimeter_km": float(perimeter_km),
        "polygon_compactness": float(compactness) if compactness is not None else None,
        "centroid_latitude": latitude,
        "centroid_longitude": longitude,
    }


def build_spatial_soc_assessment(
    farm_id: str,
    farm: dict,
    observations: list[dict],
    owner_features: dict,
    asset_inputs: dict,
    model_dir: Path,
    reference_csv: Path,
    validation_metrics_path: Path,
) -> dict:
    """Return SOC estimate, polygon/neighbour evidence, readiness and hash."""
    farm_data = _normalise_farm(farm)
    geometry = farm_data.get("geometry")
    polygon = _polygon_metrics(geometry)

    if polygon["polygon_available"]:
        area_ha = polygon["polygon_area_ha"]
        latitude = polygon["centroid_latitude"]
        longitude = polygon["centroid_longitude"]
    else:
        area_ha = _to_float(asset_inputs.get("area_ha") or farm_data.get("area_ha"))
        latitude = _to_float(farm_data.get("latitude") or farm_data.get("Latitude"))
        longitude = _to_float(farm_data.get("longitude") or farm_data.get("Longitude"))

    reference, reference_quality = _load_reference_soc(reference_csv)
    latest = max(
        observations or [],
        key=lambda item: str(item.get("observation_date") or item.get("date") or ""),
        default={},
    )
    satellite_features = {
        "latest_mean_ndvi": _to_float(latest.get("mean_ndvi")),
        "latest_vegetation_area_ha": _to_float(latest.get("vegetation_area_ha")),
        "latest_vegetation_coverage_pct": _to_float(
            latest.get("vegetation_coverage_pct", latest.get("veg_coverage_pct"))
        ),
        "latest_vegetation_health": latest.get("vegetation_health"),
        "latest_observation_date": latest.get("observation_date") or latest.get("date"),
        "latest_scene_id": latest.get("scene_id"),
    }

    model = None
    prediction = None
    model_uses_neighbours = False
    model_target = None
    model_version = None
    model_feature_columns = []
    neighbour_evidence = {
        "neighbor_count": 0,
        "nearest_distance_km": None,
        "neighbor_soc_weighted_mean": None,
        "neighbor_soc_mean": None,
        "neighbor_soc_std": None,
        "neighbor_soc_min": None,
        "neighbor_soc_max": None,
    }
    model_error = None
    legacy_prediction = None

    model_file = Path(model_dir) / "spatial_soc_catboost.cbm"
    metadata_file = Path(model_dir) / "metadata.json"
    if model_file.exists() and metadata_file.exists():
        try:
            model = SpatialSOCModel.load(model_dir)
            model_target = model.metadata.get("target")
            model_version = model.metadata.get("model_version", "spatial_soc_catboost")
            model_feature_columns = list(model.feature_columns)

            if latitude is not None and longitude is not None and not reference.empty:
                neighbour_evidence = build_neighbor_features(
                    latitude,
                    longitude,
                    reference,
                    EXPECTED_TARGET,
                    radius_km=float(model.metadata.get("neighbor_radius_km", 50.0)),
                    max_neighbors=int(model.metadata.get("neighbor_max_count", 10)),
                    power=float(model.metadata.get("neighbor_distance_weight_power", 2.0)),
                    latitude_col="Latitude",
                    longitude_col="Longitude",
                    exclude_farm_id=farm_id,
                    farm_id_col="Farm_ID",
                )

            feature_row = _prepare_owner_row(owner_features, latitude, longitude)
            feature_row.update(neighbour_evidence)
            # A legacy artifact can still be previewed, but is explicitly marked
            # as not yet trained on the required 0–30 cm target/neighbour features.
            raw_prediction, model_uses_neighbours = _predict(model, feature_row)
            if model_target == EXPECTED_TARGET:
                prediction = raw_prediction
            else:
                # Keep old artefact outputs visible only as legacy reference;
                # never feed a differently defined target into the new SOC MRV.
                legacy_prediction = raw_prediction
                prediction = None
        except Exception as exc:
            model_error = f"{type(exc).__name__}: {exc}"

    # CV error radius is only accepted when the validation file belongs to the
    # same target definition as the loaded model.
    validation = {}
    if Path(validation_metrics_path).exists():
        try:
            validation = json.loads(Path(validation_metrics_path).read_text(encoding="utf-8"))
        except Exception:
            validation = {}
    residual_radius = None
    if model_target == EXPECTED_TARGET and validation.get("target") == EXPECTED_TARGET:
        residual_radius = _to_float(validation.get("absolute_residual_p90_tC_ha"))

    uncertainty_pct = None
    lower = upper = None
    if prediction is not None and residual_radius is not None:
        lower = max(0.0, prediction - residual_radius)
        upper = prediction + residual_radius
        uncertainty_pct = residual_radius / max(abs(prediction), 1e-6) * 100.0

    baseline = _to_float(asset_inputs.get("baseline_soc_tC_ha"))
    baseline_source = asset_inputs.get("baseline_source")
    baseline_date = asset_inputs.get("baseline_date")
    if asset_inputs.get("soc_uncertainty_pct") is not None:
        uncertainty_pct = _to_float(asset_inputs.get("soc_uncertainty_pct"))

    methodology_id = asset_inputs.get("methodology_id", "GREENLEDGER-RESEARCH-MRV")
    methodology_version = asset_inputs.get("methodology_version", "1.0")
    checks = {
        "farm_polygon_registered": bool(polygon["polygon_available"]),
        "satellite_observation_available": bool(observations),
        "soc_model_available": prediction is not None,
        "model_target_is_0_30_cm": model_target == EXPECTED_TARGET,
        "spatial_neighbour_features_used_by_model": bool(model_uses_neighbours),
        "baseline_soc_documented": baseline is not None and bool(baseline_source) and bool(baseline_date),
        "soil_management_features_available": supplied_base_features >= 6,
        "uncertainty_available": uncertainty_pct is not None,
        "additionality_documented": bool(asset_inputs.get("additionality_ok", False)),
        "leakage_assessed": bool(asset_inputs.get("leakage_ok", False)),
        "permanence_assessed": bool(asset_inputs.get("permanence_ok", False)),
        "qa_qc_completed": bool(asset_inputs.get("qa_qc_ok", False)),
        "independent_verification": bool(asset_inputs.get("independent_verification_ok", False)),
    }
    limitations = []
    supplied_base_features = sum(
        1 for column in BASE_FEATURES
        if owner_features.get(column) not in (None, "")
    )
    if supplied_base_features < 6:
        limitations.append(
            "Farm soil/crop/management inputs are sparse. Add a farm_features.json record to improve the SOC model input profile."
        )
    if not polygon["polygon_available"]:
        limitations.append("No surveyed farm polygon is available; a latitude/longitude point cannot establish farm area.")
    if not observations:
        limitations.append("No Module 1 satellite observation is linked to this farm yet.")
    if model_target != EXPECTED_TARGET:
        limitations.append("The current CatBoost artifact is a legacy target model. Retrain it with the updated 0–30 cm target before using this as the new SOC MRV estimate.")
    elif model is not None:
        limitations.append(
            "The 0–30 cm training target is standardised from the source dataset. Samples shallower than 30 cm are excluded; samples deeper than 30 cm assume mean SOC% and bulk density are representative of 0–30 cm. Validate with actual 0–30 cm laboratory composites before operational MRV."
        )
    if not model_uses_neighbours:
        limitations.append("Spatial-neighbour evidence is calculated and displayed, but the currently loaded CatBoost artifact was not trained with neighbour features. Retraining is required to include it in the prediction.")
    if reference_quality == "approximate_locality_coordinates":
        limitations.append("The source CSV marks its coordinates as approximate locality coordinates; nearby SOC records are contextual evidence, not surveyed neighbouring farm samples.")
    if baseline is None:
        limitations.append("A dated, documented baseline SOC measurement is required to calculate SOC change and CO2e outcome.")
    if baseline is not None and not baseline_source:
        limitations.append("Baseline SOC has no recorded source/provenance.")
    if baseline is not None and not baseline_date:
        limitations.append("Baseline SOC has no recorded measurement date.")
    if uncertainty_pct is None:
        limitations.append("No compatible spatial cross-validation residual interval or supplied uncertainty value is available.")
    for key, message in [
        ("additionality_documented", "Additionality evidence is incomplete."),
        ("leakage_assessed", "Leakage assessment is incomplete."),
        ("permanence_assessed", "Permanence/risk assessment is incomplete."),
        ("qa_qc_completed", "QA/QC evidence is incomplete."),
        ("independent_verification", "Independent verification has not been recorded."),
    ]:
        if not checks[key]:
            limitations.append(message)

    readiness = {
        "methodology_id": methodology_id,
        "methodology_version": methodology_version,
        "checks": checks,
        "passed": sum(bool(value) for value in checks.values()),
        "total": len(checks),
        "status": "READY_FOR_INTERNAL_MRV_REVIEW" if all(checks.values()) else "ESTIMATE_ONLY",
    }

    model_payload = {
        "model": "CatBoost Spatial SOC",
        "model_version": model_version,
        "target": model_target,
        "prediction_tC_ha": prediction,
        "uncertainty_pct": uncertainty_pct,
        "neighbour_evidence": neighbour_evidence,
        "model_uses_neighbour_features": model_uses_neighbours,
    }
    evidence_payload = {
        "farm_id": farm_id,
        "farm_geometry": geometry,
        "polygon": polygon,
        "satellite_observation": satellite_features,
        "soc_model": model_payload,
        "baseline_soc_tC_ha": baseline,
        "baseline_source": baseline_source,
        "baseline_date": baseline_date,
        "methodology": {"id": methodology_id, "version": methodology_version},
    }
    evidence_hash = _canonical_hash(evidence_payload)

    return {
        **polygon,
        "area_ha": area_ha,
        "project_soc_tC_ha": prediction,
        "legacy_model_prediction_tC_ha": legacy_prediction,
        "baseline_soc_tC_ha": baseline,
        "baseline_source": baseline_source,
        "baseline_date": baseline_date,
        "soc_uncertainty_pct": uncertainty_pct,
        "soc_prediction_lower_tC_ha": lower,
        "soc_prediction_upper_tC_ha": upper,
        "uncertainty_source": (
            "P90 absolute residual from spatial GroupKFold validation"
            if residual_radius is not None else
            "farm-specific value supplied in asset_inputs.json" if asset_inputs.get("soc_uncertainty_pct") is not None else None
        ),
        "model_name": "CatBoost Spatial SOC",
        "model_version": model_version,
        "model_target": model_target,
        "model_soc_depth_cm": 30 if model_target == EXPECTED_TARGET else None,
        "model_uses_spatial_neighbour_features": model_uses_neighbours,
        "model_feature_columns": model_feature_columns,
        "model_validation_mae_tC_ha": _to_float(validation.get("mae_tC_ha")) if validation.get("target") == EXPECTED_TARGET else None,
        "model_validation_rmse_tC_ha": _to_float(validation.get("rmse_tC_ha")) if validation.get("target") == EXPECTED_TARGET else None,
        "model_validation_r2": _to_float(validation.get("r2")) if validation.get("target") == EXPECTED_TARGET else None,
        "spatial_neighbor_count": int(neighbour_evidence.get("neighbor_count") or 0),
        "nearest_neighbor_km": _to_float(neighbour_evidence.get("nearest_distance_km")),
        "spatial_weighted_soc_tC_ha": _to_float(neighbour_evidence.get("neighbor_soc_weighted_mean")),
        "neighbor_evidence": neighbour_evidence,
        "neighbor_reference_quality": reference_quality,
        "satellite_features": satellite_features,
        "methodology_id": methodology_id,
        "methodology_version": methodology_version,
        "methodology_readiness": readiness,
        "evidence_hash": evidence_hash,
        "limitations": limitations + ([model_error] if model_error else []),
        "soc_model_error": model_error,
        "owner_feature_count": supplied_base_features,
    }
