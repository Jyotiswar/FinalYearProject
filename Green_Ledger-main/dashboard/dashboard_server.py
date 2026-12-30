from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent
DATA = BASE / "data"
STATIC = BASE / "static"
MODULE0_URL = "http://127.0.0.1:8000"

# Reuse the spatial SOC package from the repository's downstream MRV extension.
SPATIAL_EXTENSION = PROJECT_ROOT / "spatial_carbon_extension"
if str(SPATIAL_EXTENSION) not in sys.path:
    sys.path.insert(0, str(SPATIAL_EXTENSION))

from greenledger_asset.observations import (  # noqa: E402
    fetch_farm,
    fetch_observations,
    normalize_observation,
)
from greenledger_asset.asset import build_carbon_asset  # noqa: E402
from greenledger_asset.ndvi import render_ndvi_png  # noqa: E402
from greenledger_asset.spatial_soc import build_spatial_soc_assessment  # noqa: E402
from greenledger_asset.validation_api import validation_points  # noqa: E402

SOC_MODEL_DIR = SPATIAL_EXTENSION / "models" / "spatial_soc"
REFERENCE_SOC_CSV = PROJECT_ROOT / "module0" / "data" / "CropDataset-Enhanced_fixed.csv"
VALIDATION_DIR = DATA / "validation"
app = FastAPI(title="GreenLedger Carbon Asset Dashboard", version="2.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def asset_inputs(farm_id: str) -> dict:
    path = DATA / "farms" / farm_id / "asset_inputs.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def farm_owner_features(farm_id: str, csv_record: dict | None = None) -> dict:
    """Load optional farmer/soil covariates for CatBoost.

    Module 0 currently stores farmer name, farm name and polygon. Additional
    soil/management measurements can be supplied per farm in
    dashboard/data/farms/<FARM_ID>/farm_features.json.
    """
    folder = DATA / "farms" / farm_id
    for filename in ("farm_features.json", "owner_features.json"):
        path = folder / filename
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return dict(csv_record or {})


def get_farm_and_csv_record(farm_id: str):
    try:
        farm = fetch_farm(MODULE0_URL, farm_id)
        return farm, None
    except requests.RequestException:
        pass
    except Exception:
        pass

    try:
        response = requests.get(
            f"{MODULE0_URL}/api/dataset/farms/{farm_id}", timeout=30
        )
        response.raise_for_status()
        row = response.json()
        farm = {
            "farm_id": row.get("Farm_ID", farm_id),
            "farm_name": row.get("Farm_ID", farm_id),
            "area_ha": None,
            "latitude": row.get("Latitude"),
            "longitude": row.get("Longitude"),
            "crop": row.get("Crop"),
            "soil_type": row.get("Soil_Type"),
            "location_type": row.get("Location Type"),
        }
        return farm, row
    except Exception as exc:
        raise HTTPException(404, f"Farm '{farm_id}' is not registered or found in the reference CSV: {exc}")


def _build_asset(farm_id: str) -> dict:
    farm, csv_record = get_farm_and_csv_record(farm_id)
    try:
        raw_observations = fetch_observations(MODULE0_URL, farm_id)
    except Exception:
        raw_observations = []

    observations = [normalize_observation(item) for item in raw_observations]
    inputs = asset_inputs(farm_id)
    owner_features = farm_owner_features(farm_id, csv_record)

    assessment = build_spatial_soc_assessment(
        farm_id=farm_id,
        farm=farm,
        observations=raw_observations,
        owner_features=owner_features,
        asset_inputs=inputs,
        model_dir=SOC_MODEL_DIR,
        reference_csv=REFERENCE_SOC_CSV,
        validation_metrics_path=VALIDATION_DIR / "metrics.json",
    )
    inputs.update(assessment)
    # Prefer complete farmer-supplied profiles over a model prediction.
    try:
        response = requests.get(f"http://127.0.0.1:8002/api/farms/{farm_id}/soil-data", timeout=5)
        response.raise_for_status()
        soil = response.json()
        profiles = soil.get("profiles", [])
        if profiles:
            latest = profiles[-1]
            inputs.update(project_soc_tC_ha=latest["soc_tC_ha"], model_name="Farmer-supplied SOC calculation (unverified)", model_version=None, model_target="SOC stock 0-30 cm", model_soc_depth_cm=30, model_uses_spatial_neighbour_features=False, baseline_soc_tC_ha=None, baseline_source=None, baseline_date=None, soc_uncertainty_pct=None, uncertainty_source=None, soc_prediction_lower_tC_ha=None, soc_prediction_upper_tC_ha=None, model_validation_mae_tC_ha=None, model_validation_rmse_tC_ha=None, model_validation_r2=None, evidence_hash=None, methodology_readiness={}, status="ESTIMATE_ONLY", limitations=["Farmer-supplied values are unverified; synthetic inputs are demonstration only. No verified credits or quantified uncertainty."])
            if len(profiles)>1:
                inputs.update(baseline_soc_tC_ha=profiles[0]["soc_tC_ha"], baseline_date=profiles[0]["date"], baseline_source="Farmer-supplied profile (unverified)")
    except (requests.RequestException, ValueError, KeyError):
        pass

    # A farmer can enter a documented polygon area explicitly for a test record,
    # but coordinates alone are never converted into an assumed field size.
    if inputs.get("area_ha") is None:
        inputs["area_ha"] = inputs.get("polygon_area_ha") or farm.get("area_ha")

    asset = build_carbon_asset(farm_id, farm, observations, inputs)
    asset["farm_attributes"] = {
        key: owner_features.get(key)
        for key in (
            "Crop", "Soil_Type", "Irrigation_Type", "SOC(%)",
            "SOC_Stock(tC/ha)", "Bulk_Density(g/cm³)", "Depth(cm)", "Coarse_Fragment(%)",
            "Fertilizer_Used(tons)", "Pesticide_Used(kg)",
            "Yield(tons)", "Water_Usage(cubic meters)",
        )
        if owner_features.get(key) is not None
    }
    return asset


@app.get("/api/asset/{farm_id}")
def api_asset(farm_id: str):
    try:
        return _build_asset(farm_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Carbon asset generation failed: {type(exc).__name__}: {exc}")


@app.get("/api/soc/{farm_id}")
def api_soc(farm_id: str):
    """Expose the downstream CatBoost SOC estimate and its spatial evidence."""
    asset = _build_asset(farm_id)
    return {
        "farm_id": farm_id,
        "soc_prediction_tC_ha": asset.get("project_soc_tC_ha"),
        "soc_depth_cm": asset.get("project_soc_depth_cm"),
        "model_target": asset.get("model_target"),
        "model_name": asset.get("model_name"),
        "model_uses_spatial_neighbour_features": asset.get("model_uses_spatial_neighbour_features"),
        "spatial_neighbor_count": asset.get("spatial_neighbor_count"),
        "nearest_neighbor_km": asset.get("nearest_neighbor_km"),
        "spatial_weighted_soc_tC_ha": asset.get("spatial_weighted_soc_tC_ha"),
        "polygon_area_ha": asset.get("polygon_area_ha"),
        "soc_prediction_lower_tC_ha": asset.get("model_prediction_lower_tC_ha"),
        "soc_prediction_upper_tC_ha": asset.get("model_prediction_upper_tC_ha"),
        "limitations": asset.get("limitations", []),
    }


@app.get("/api/csv-farm/{farm_id}")
def api_csv_farm(farm_id: str):
    try:
        response = requests.get(
            f"{MODULE0_URL}/api/dataset/farms/{farm_id}", timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        raise HTTPException(404, f"Reference farm data unavailable: {exc}")


@app.get("/api/observations/{farm_id}")
def api_observations(farm_id: str):
    try:
        observations = fetch_observations(MODULE0_URL, farm_id)
        return [normalize_observation(item) for item in observations]
    except Exception as exc:
        raise HTTPException(502, f"Module 0 observation API unavailable: {exc}")


@app.get("/api/validation")
def api_validation():
    path = VALIDATION_DIR / "metrics.json"
    if not path.exists():
        return {"available": False}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"available": False}


@app.get("/api/validation/points")
def api_validation_points():
    return validation_points(VALIDATION_DIR / "soc_validation.csv")


def ensure_ndvi_png(farm_id: str):
    folder = DATA / "farms" / farm_id
    array_path = folder / "ndvi.npy"
    png_path = folder / "ndvi.png"
    if array_path.exists() and (
        not png_path.exists() or array_path.stat().st_mtime > png_path.stat().st_mtime
    ):
        render_ndvi_png(array_path, png_path)
    return png_path if png_path.exists() else None


@app.get("/api/ndvi/{farm_id}.png")
def api_ndvi(farm_id: str):
    path = ensure_ndvi_png(farm_id)
    if not path:
        raise HTTPException(404, "No polygon-clipped NDVI raster is available for this farm.")
    return FileResponse(path, media_type="image/png")


@app.get("/dashboard/{farm_id}", response_class=HTMLResponse)
def dashboard(farm_id: str):
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    return html.replace("__FARM_ID__", farm_id)


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--module0", default="http://127.0.0.1:8000")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    MODULE0_URL = args.module0
    uvicorn.run(app, host=args.host, port=args.port)
