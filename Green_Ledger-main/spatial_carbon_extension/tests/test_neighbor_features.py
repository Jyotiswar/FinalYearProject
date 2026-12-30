import pandas as pd

from spatial_carbon.neighbor_features import build_neighbor_features


def test_neighbor_features_exclude_same_farm_id():
    reference = pd.DataFrame([
        {"Farm_ID": "A", "Latitude": 19.0, "Longitude": 74.0, "SOC_Stock_0_30cm_tC_ha": 10.0},
        {"Farm_ID": "B", "Latitude": 19.1, "Longitude": 74.1, "SOC_Stock_0_30cm_tC_ha": 20.0},
        {"Farm_ID": "C", "Latitude": 19.2, "Longitude": 74.2, "SOC_Stock_0_30cm_tC_ha": 30.0},
    ])
    result = build_neighbor_features(
        19.0, 74.0, reference, "SOC_Stock_0_30cm_tC_ha",
        radius_km=50, max_neighbors=10, exclude_farm_id="A",
    )
    assert result["neighbor_count"] == 2
    assert result["neighbor_soc_mean"] == 25.0
    assert result["nearest_distance_km"] > 0


def test_no_reference_neighbours_returns_empty_values():
    reference = pd.DataFrame(columns=["Farm_ID", "Latitude", "Longitude", "SOC_Stock_0_30cm_tC_ha"])
    result = build_neighbor_features(
        19.0, 74.0, reference, "SOC_Stock_0_30cm_tC_ha"
    )
    assert result["neighbor_count"] == 0
    assert pd.isna(result["neighbor_soc_weighted_mean"])
