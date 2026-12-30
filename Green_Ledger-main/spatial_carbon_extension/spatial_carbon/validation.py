"""Spatially grouped cross-validation with fold-safe neighbour features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .model import SpatialSOCModel
from .neighbor_features import NEIGHBOR_FEATURE_COLUMNS, add_spatial_features


def make_spatial_groups(df: pd.DataFrame, cell_deg: float = 0.5) -> pd.Series:
    lat = np.floor(df["Latitude"] / cell_deg).astype(int)
    lon = np.floor(df["Longitude"] / cell_deg).astype(int)
    return lat.astype(str) + "_" + lon.astype(str)


def spatial_group_cv(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    categorical: list[str] | None = None,
    n_splits: int = 5,
    cell_deg: float = 0.5,
    radius_km: float = 50.0,
    max_neighbors: int = 10,
    power: float = 2.0,
):
    """Validate geographically separated folds without neighbour target leakage."""
    groups = make_spatial_groups(df, cell_deg)
    unique_groups = groups.nunique()
    if unique_groups < 2:
        raise ValueError("Spatial GroupKFold requires at least two geographic groups.")
    splitter = GroupKFold(n_splits=min(int(n_splits), int(unique_groups)))

    model_features = list(features) + NEIGHBOR_FEATURE_COLUMNS
    results, predictions = [], []

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(df, df[target], groups), 1
    ):
        train_rows = df.iloc[train_idx].copy()
        valid_rows = df.iloc[valid_idx].copy()

        # A training row cannot use its own SOC target as a neighbour feature.
        train_x = add_spatial_features(
            train_rows, train_rows, target,
            radius_km, max_neighbors, power,
            exclude_self=True,
        )
        # Validation rows can only see reference SOC from the training fold.
        valid_x = add_spatial_features(
            valid_rows, train_rows, target,
            radius_km, max_neighbors, power,
            exclude_self=False,
        )

        model = SpatialSOCModel().fit(
            train_x[model_features],
            train_rows[target],
            cat_features=categorical or [],
        )
        pred = model.predict(valid_x[model_features])
        fold_metrics = model.evaluate(valid_x[model_features], valid_rows[target])
        fold_metrics.update({
            "fold": fold,
            "train_n": int(len(train_idx)),
            "valid_n": int(len(valid_idx)),
        })
        results.append(fold_metrics)

        ids = (
            valid_rows["Farm_ID"].astype(str).tolist()
            if "Farm_ID" in valid_rows.columns
            else valid_rows.index.astype(str).tolist()
        )
        for farm_id, actual, predicted in zip(
            ids, valid_rows[target].tolist(), pred.tolist()
        ):
            predictions.append({
                "farm_id": farm_id,
                "actual_soc_tC_ha": float(actual),
                "predicted_soc_tC_ha": float(predicted),
                "fold": fold,
            })

    return pd.DataFrame(results), pd.DataFrame(predictions)
