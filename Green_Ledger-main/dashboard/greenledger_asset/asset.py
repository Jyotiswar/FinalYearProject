from __future__ import annotations

from datetime import datetime, timezone


def _num(value):
    try:
        return float(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def area_ha_from_farm(farm: dict):
    """Read area from a flattened farm or a GeoJSON Feature properties block."""
    properties = farm.get("properties", {}) if isinstance(farm, dict) else {}
    for source in (farm, properties):
        for key in ("area_ha", "farm_area_ha", "geodesic_area_ha", "polygon_area_ha"):
            value = _num(source.get(key))
            if value is not None and value > 0:
                return value
    return None


def _latest_observation(observations: list[dict]) -> dict:
    if not observations:
        return {}
    return max(
        observations,
        key=lambda item: str(
            item.get("observation_date") or item.get("date") or item.get("observed_at") or ""
        ),
    )


def build_carbon_asset(
    farm_id: str,
    farm: dict,
    observations: list[dict],
    inputs: dict | None = None,
):
    """Build an evidence-oriented estimate; never equate a prediction with a credit."""
    inputs = inputs or {}
    properties = farm.get("properties", {}) if farm.get("type") == "Feature" else {}
    farm_name = farm.get("farm_name") or properties.get("farm_name") or farm.get("name")
    area = _num(inputs.get("area_ha")) or area_ha_from_farm(farm)

    latest = _latest_observation(observations)
    ndvi = _num(latest.get("mean_ndvi", latest.get("latest_mean_ndvi")))
    coverage = _num(
        latest.get("vegetation_coverage_pct", latest.get("veg_coverage_pct"))
    )

    baseline = _num(inputs.get("baseline_soc_tC_ha"))
    project = _num(inputs.get("project_soc_tC_ha"))
    uncertainty = _num(inputs.get("soc_uncertainty_pct"))

    soc_change = (
        project - baseline
        if project is not None and baseline is not None
        else None
    )
    total_project_stock = project * area if project is not None and area is not None else None
    total_baseline_stock = baseline * area if baseline is not None and area is not None else None
    total_soc_change = soc_change * area if soc_change is not None and area is not None else None
    co2e = total_soc_change * 44.0 / 12.0 if total_soc_change is not None else None

    # A conservative amount reduces positive removals and makes negative stock
    # changes more conservative. This is an estimate, not registry issuance.
    conservative = None
    if co2e is not None and uncertainty is not None:
        conservative = co2e - abs(co2e) * max(0.0, uncertainty) / 100.0

    return {
        "result_type": "GREENLEDGER_CARBON_ASSET_ESTIMATE",
        "farm_id": farm_id,
        "farm_name": farm_name,
        "area_ha": area,
        "polygon_available": bool(inputs.get("polygon_available", farm.get("geometry") is not None)),
        "latest_mean_ndvi": ndvi,
        "latest_vegetation_coverage_pct": coverage,
        "latest_vegetation_area_ha": _num(latest.get("vegetation_area_ha")),
        "latest_vegetation_health": latest.get("vegetation_health"),
        "latest_observation_date": latest.get("observation_date") or latest.get("date"),
        "ndvi_observation_count": len(observations or []),
        "baseline_soc_tC_ha": baseline,
        "baseline_source": inputs.get("baseline_source"),
        "baseline_date": inputs.get("baseline_date"),
        "project_soc_tC_ha": project,
        "project_soc_depth_cm": inputs.get("model_soc_depth_cm", 30),
        "total_project_soc_stock_tC": total_project_stock,
        "total_baseline_soc_stock_tC": total_baseline_stock,
        "soc_change_tC_ha": soc_change,
        "total_soc_change_tC": total_soc_change,
        "estimated_removal_tCO2e": co2e,
        "conservative_removal_tCO2e": conservative,
        "uncertainty_pct": uncertainty,
        "uncertainty_source": inputs.get("uncertainty_source"),
        # A 0–100 Carbon Score must be supplied by a documented scoring
        # methodology. NDVI or SOC values are not silently relabelled as a score.
        "carbon_score_100": _num(inputs.get("carbon_score_100")),
        "carbon_score_status": (
            "CONFIGURED" if _num(inputs.get("carbon_score_100")) is not None
            else "SCORING_METHODOLOGY_NOT_CONFIGURED"
        ),
        "model_name": inputs.get("model_name"),
        "model_version": inputs.get("model_version"),
        "model_target": inputs.get("model_target"),
        "model_uses_spatial_neighbour_features": bool(
            inputs.get("model_uses_spatial_neighbour_features", False)
        ),
        "model_prediction_lower_tC_ha": _num(inputs.get("soc_prediction_lower_tC_ha")),
        "model_prediction_upper_tC_ha": _num(inputs.get("soc_prediction_upper_tC_ha")),
        "model_validation_mae_tC_ha": _num(inputs.get("model_validation_mae_tC_ha")),
        "model_validation_rmse_tC_ha": _num(inputs.get("model_validation_rmse_tC_ha")),
        "model_validation_r2": _num(inputs.get("model_validation_r2")),
        "spatial_neighbor_count": int(inputs.get("spatial_neighbor_count", 0) or 0),
        "nearest_neighbor_km": _num(inputs.get("nearest_neighbor_km")),
        "spatial_weighted_soc_tC_ha": _num(inputs.get("spatial_weighted_soc_tC_ha")),
        "neighbor_evidence": inputs.get("neighbor_evidence", {}),
        "neighbor_reference_quality": inputs.get("neighbor_reference_quality"),
        "polygon_area_ha": _num(inputs.get("polygon_area_ha")) or area,
        "polygon_perimeter_km": _num(inputs.get("polygon_perimeter_km")),
        "polygon_compactness": _num(inputs.get("polygon_compactness")),
        "centroid_latitude": _num(inputs.get("centroid_latitude")),
        "centroid_longitude": _num(inputs.get("centroid_longitude")),
        "satellite_features": inputs.get("satellite_features", {}),
        "methodology_id": inputs.get("methodology_id"),
        "methodology_version": inputs.get("methodology_version"),
        "methodology_readiness": inputs.get("methodology_readiness", {}),
        "evidence_hash": inputs.get("evidence_hash"),
        "status": inputs.get("status") or inputs.get("methodology_readiness", {}).get("status", "ESTIMATE_ONLY"),
        "limitations": inputs.get("limitations", []),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
