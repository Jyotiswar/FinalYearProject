"""Train the downstream CatBoost SOC model for a standard 0–30 cm layer.

SAM/SILVIA is not trained here. This is a separate soil-carbon MRV model.
The model uses farm/soil/management features plus fold-safe nearby SOC context.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from spatial_carbon.model import SpatialSOCModel
from spatial_carbon.neighbor_features import NEIGHBOR_FEATURE_COLUMNS, add_spatial_features
from spatial_carbon.validation import spatial_group_cv

CATEGORICAL = ["Crop", "Irrigation_Type", "Soil_Type", "Season"]
BASE_FEATURES = [
    "Latitude", "Longitude", "Crop",
    "Nitrogen - High", "Nitrogen - Medium", "Nitrogen - Low",
    "Phosphorous - High", "Phosphorous - Medium", "Phosphorous - Low",
    "Potassium - High", "Potassium - Medium", "Potassium - Low",
    "pH - Acidic", "pH - Neutral", "pH - Alkaline",
    "Irrigation_Type", "Fertilizer_Used(tons)", "Pesticide_Used(kg)",
    "Yield(tons)", "Soil_Type", "Season", "Water_Usage(cubic meters)",
]
TARGET = "SOC_Stock_0_30cm_tC_ha"


def prepare_training_frame(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    percent_columns = [
        "Nitrogen - High", "Nitrogen - Medium", "Nitrogen - Low",
        "Phosphorous - High", "Phosphorous - Medium", "Phosphorous - Low",
        "Potassium - High", "Potassium - Medium", "Potassium - Low",
        "pH - Acidic", "pH - Neutral", "pH - Alkaline",
    ]
    for col in percent_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace("%", "", regex=False),
                errors="coerce",
            )

    numeric_columns = [
        "Latitude", "Longitude", "Fertilizer_Used(tons)",
        "Pesticide_Used(kg)", "Yield(tons)", "Water_Usage(cubic meters)",
        "SOC(%)", "Bulk_Density(g/cm³)", "Depth(cm)", "Coarse_Fragment(%)",
    ]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    required = {"Latitude", "Longitude", "SOC(%)", "Bulk_Density(g/cm³)", "Depth(cm)", "Coarse_Fragment(%)"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required SOC/coordinate columns: {sorted(missing)}")

    # Standardise the stock to a 0–30 cm layer. A sample shallower than 30 cm
    # cannot support a 0–30 cm stock estimate, so exclude it rather than
    # extrapolating below the sampled soil depth. For samples deeper than 30 cm,
    # this proportional calculation assumes the reported mean SOC% and bulk
    # density represent the 0–30 cm layer; use actual 0–30 cm lab composites
    # for production-grade SOC MRV.
    df = df.dropna(subset=["Depth(cm)"]).copy()
    df = df[df["Depth(cm)"] >= 30.0].copy()
    df[TARGET] = (
        df["SOC(%)"]
        * df["Bulk_Density(g/cm³)"]
        * 30.0
        * 0.1
        * (1.0 - df["Coarse_Fragment(%)"] / 100.0)
    )

    df = df.dropna(subset=["Latitude", "Longitude", TARGET]).copy()
    for col in CATEGORICAL:
        if col in df.columns:
            df[col] = df[col].fillna("Missing").astype(str)

    absent_features = set(BASE_FEATURES) - set(df.columns)
    if absent_features:
        raise ValueError(f"CSV is missing model features: {sorted(absent_features)}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--model-dir", default="models/spatial_soc")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cell-deg", type=float, default=0.5)
    parser.add_argument("--radius-km", type=float, default=50.0)
    parser.add_argument("--max-neighbors", type=int, default=10)
    parser.add_argument("--neighbor-power", type=float, default=2.0)
    args = parser.parse_args()

    df = prepare_training_frame(args.csv)
    model_features = BASE_FEATURES + NEIGHBOR_FEATURE_COLUMNS

    fold_scores, oof = spatial_group_cv(
        df=df,
        features=BASE_FEATURES,
        target=TARGET,
        categorical=CATEGORICAL,
        n_splits=args.folds,
        cell_deg=args.cell_deg,
        radius_km=args.radius_km,
        max_neighbors=args.max_neighbors,
        power=args.neighbor_power,
    )

    output_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dashboard_validation = (
        Path(__file__).resolve().parents[1]
        / "dashboard" / "data" / "validation"
    )
    dashboard_validation.mkdir(parents=True, exist_ok=True)
    oof.to_csv(dashboard_validation / "soc_validation.csv", index=False)

    absolute_errors = (oof["actual_soc_tC_ha"] - oof["predicted_soc_tC_ha"]).abs()
    residual_p90 = float(absolute_errors.quantile(0.90)) if len(absolute_errors) else None
    mean_target = float(oof["actual_soc_tC_ha"].mean()) if len(oof) else None
    metrics = {
        "available": True,
        "target": TARGET,
        "depth_cm": 30,
        "validation": "spatial GroupKFold; fold-safe neighbour features",
        "rows": int(len(oof)),
        "mae_tC_ha": float(mean_absolute_error(oof["actual_soc_tC_ha"], oof["predicted_soc_tC_ha"])),
        "rmse_tC_ha": float(mean_squared_error(oof["actual_soc_tC_ha"], oof["predicted_soc_tC_ha"]) ** 0.5),
        "r2": float(r2_score(oof["actual_soc_tC_ha"], oof["predicted_soc_tC_ha"])),
        "absolute_residual_p90_tC_ha": residual_p90,
        "mean_target_tC_ha": mean_target,
        "uncertainty_note": "P90 absolute spatial-CV residual radius; an empirical model-error indicator, not a certified uncertainty statement.",
    }
    (dashboard_validation / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    fold_scores.to_csv(output_dir / "spatial_cv_results.csv", index=False)

    # Final model training features exclude each row's own target from neighbours.
    X = add_spatial_features(
        df, df, TARGET,
        radius_km=args.radius_km,
        max_neighbors=args.max_neighbors,
        power=args.neighbor_power,
        exclude_self=True,
    )
    model = SpatialSOCModel().fit(X[model_features], df[TARGET], CATEGORICAL)
    model.metadata = {
        "target": TARGET,
        "depth_cm": 30,
        "units": "tC/ha",
        "validation": "spatial GroupKFold",
        "cell_deg": args.cell_deg,
        "categorical_columns": CATEGORICAL,
        "base_features": BASE_FEATURES,
        "neighbor_features": NEIGHBOR_FEATURE_COLUMNS,
        "neighbor_radius_km": args.radius_km,
        "neighbor_max_count": args.max_neighbors,
        "neighbor_distance_weight_power": args.neighbor_power,
        "polygon_area_role": "used for farm-total stock and CO2e conversion; not used as a SOC-density predictor feature because labelled training polygons are not present in the source CSV",
        "target_standardization_assumption": "Rows with sample depth below 30 cm are excluded. For samples deeper than 30 cm, the reported mean SOC percent and bulk density are assumed representative of the 0-30 cm layer; validate using actual 0-30 cm laboratory composites before operational MRV.",
    }
    model.save(output_dir)
    print("Saved spatial 0–30 cm SOC model:", output_dir)
    print("Validation metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
