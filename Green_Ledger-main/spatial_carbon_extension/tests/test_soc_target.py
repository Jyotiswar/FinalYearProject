import pandas as pd

from train_spatial_soc import TARGET, prepare_training_frame


def _row(farm_id, depth_cm):
    return {
        "Farm_ID": farm_id,
        "Latitude": 19.0,
        "Longitude": 74.0,
        "Crop": "Cotton",
        "Nitrogen - High": "20%",
        "Nitrogen - Medium": "50%",
        "Nitrogen - Low": "30%",
        "Phosphorous - High": "20%",
        "Phosphorous - Medium": "50%",
        "Phosphorous - Low": "30%",
        "Potassium - High": "20%",
        "Potassium - Medium": "50%",
        "Potassium - Low": "30%",
        "pH - Acidic": "10%",
        "pH - Neutral": "80%",
        "pH - Alkaline": "10%",
        "Irrigation_Type": "Canal",
        "Fertilizer_Used(tons)": 0.2,
        "Pesticide_Used(kg)": 1.0,
        "Yield(tons)": 2.0,
        "Soil_Type": "Black Soil",
        "Season": "Kharif",
        "Water_Usage(cubic meters)": 5000,
        "SOC(%)": 0.5,
        "Bulk_Density(g/cm³)": 1.2,
        "Depth(cm)": depth_cm,
        "Coarse_Fragment(%)": 5.0,
    }


def test_training_target_is_standardised_to_30cm_and_shallow_sample_excluded(tmp_path):
    csv_path = tmp_path / "soil.csv"
    pd.DataFrame([_row("A", 30.0), _row("B", 20.0)]).to_csv(csv_path, index=False)

    df = prepare_training_frame(csv_path)

    assert len(df) == 1
    assert df.iloc[0]["Farm_ID"] == "A"
    # 0.5% * 1.2 g/cm3 * 30 cm * 0.1 * 0.95 fine-earth fraction
    assert abs(float(df.iloc[0][TARGET]) - 1.71) < 1e-9
