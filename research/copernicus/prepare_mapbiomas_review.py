"""Prepare an auditable annual MapBiomas SOC review queue, not a training CSV.

Source: MapBiomas Soil Collection 3 beta, DOI 10.60502/SoilData/IUZOAK.
Sampling year is retained as supplied. Do not invent a sample day or use
these rows in the exact-date matching/training workflow.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

DOI = "https://doi.org/10.60502/SoilData/IUZOAK"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(modeling_path, platform_path, out, version):
    model = pd.read_csv(modeling_path, sep="\t")
    platform = pd.read_csv(platform_path, sep="\t")
    selected = model[
        (model.data_ano >= 2017)
        & (model.PSEUDOSAND_index == 0)
        & (model.PSEUDOROCK_index == 0)
        & (model.profund_inf == 30)
        & model.soc_stock_gm2_cum.notna()
        & model.coord_x.between(-180, 180)
        & model.coord_y.between(-80, 84)
    ].copy()
    if selected.id.duplicated().any():
        raise ValueError("Duplicate exact-depth IDs require review")

    source = platform[["dataset_id", "observacao_id", "camada_id",
                       "dataset_titulo", "dataset_licenca"]].copy()
    joined = selected.merge(source, on=["dataset_id", "observacao_id", "camada_id"],
                            how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Missing raw source row")

    result = pd.DataFrame({
        "profile_id": "MAPBIOMAS_" + joined.id.astype(str),
        "source_dataset_id": joined.dataset_id,
        "source_observation_id": joined.observacao_id,
        "source_title": joined.dataset_titulo,
        "upstream_license": joined.dataset_licenca,
        "latitude": joined.coord_y,
        "longitude": joined.coord_x,
        "sample_year": joined.data_ano.astype(int),
        "date_precision": "YEAR_ONLY",
        "depth_top_cm": 0,
        "depth_bottom_cm": 30,
        "published_soc_g_m2": joined.soc_stock_gm2_cum,
        "published_soc_tC_ha": joined.soc_stock_gm2_cum * 0.01,
        "forest_inventory_flag": joined.IFN_index.astype(bool),
        "state": joined.estado_nome,
        "biome": joined.bioma_nome,
        "land_cover_status": "UNSCREENED",
        "coordinate_uncertainty_status": "NOT_DOCUMENTED_IN_TABLE",
        "target_provenance_status": "PUBLISHED_STOCK_REQUIRES_METHOD_REVIEW",
        "review_status": "NOT_TRAINING_READY",
        "source_doi": DOI,
        "source_version": version,
    })
    result["review_note"] = result.apply(
        lambda r: "; ".join(
            ["Annual imagery only; check land cover, coordinate accuracy and source method"]
            + (["zero published stock requires review"] if r.published_soc_tC_ha == 0 else [])
            + (["forest inventory"] if r.forest_inventory_flag else [])
        ), axis=1)
    result = result.sort_values(["sample_year", "profile_id"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "mapbiomas_annual_review_candidates.csv"
    result.to_csv(path, index=False)

    summary = {
        "source_doi": DOI,
        "source_version": version,
        "modeling_file_sha256": digest(modeling_path),
        "platform_file_sha256": digest(platform_path),
        "candidate_file_sha256": digest(path),
        "modeling_rows": len(model),
        "modeling_unique_profiles": int(model.id.nunique()),
        "review_candidates": len(result),
        "states": int(result.state.nunique()),
        "by_year": {str(k): int(v) for k, v in result.sample_year.value_counts().sort_index().items()},
        "zero_stock_review": int(result.published_soc_tC_ha.eq(0).sum()),
        "forest_inventory_flag": int(result.forest_inventory_flag.sum()),
        "upstream_licenses": {str(k): int(v) for k, v in result.upstream_license.value_counts().items()},
        "training_ready": 0,
        "note": "Year-only stock inventory. No satellite matching or agricultural eligibility established."
    }
    (out / "mapbiomas_annual_review_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modeling", required=True, type=Path)
    parser.add_argument("--platform", required=True, type=Path)
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "outputs" / "mapbiomas_review")
    args = parser.parse_args()
    prepare(args.modeling, args.platform, args.out, args.source_version)
