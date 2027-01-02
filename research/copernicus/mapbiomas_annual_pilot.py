"""Exploratory annual satellite acquisition for year-only MapBiomas records.

Uses the full calendar year BEFORE the reported soil sampling year. It does
not create a fake sampling date or feed the existing exact-date trainer.
Default mode is a dry run; --run explicitly permits Copernicus API requests.
"""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE / "outputs" / "mapbiomas_review" / "mapbiomas_annual_review_candidates.csv"
DEFAULT_OUT = BASE / "outputs" / "mapbiomas_annual_pilot"
FEATURE_VERSION = "CDSE_ANNUAL_PREVIOUS_YEAR_QUARTERS_V1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quarters(sample_year):
    """Four non-overlapping, strictly pre-sampling-year UTC time windows."""
    y = int(sample_year) - 1
    starts = [datetime(y, m, 1, tzinfo=timezone.utc) for m in (1, 4, 7, 10)]
    starts += [datetime(y + 1, 1, 1, tzinfo=timezone.utc)]
    return [(i + 1, starts[i], starts[i + 1] - timedelta(milliseconds=1)) for i in range(4)]


def select_candidates(path, limit, source_dataset):
    data = pd.read_csv(path)
    required = {"profile_id", "source_dataset_id", "sample_year", "date_precision",
                "published_soc_tC_ha", "latitude", "longitude", "forest_inventory_flag",
                "review_status", "depth_top_cm", "depth_bottom_cm"}
    if required - set(data.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(data.columns))}")
    if data.profile_id.isna().any() or data.profile_id.duplicated().any():
        raise ValueError("Input must contain unique profile identifiers")
    if not data.date_precision.eq("YEAR_ONLY").all() or "sample_date" in data.columns:
        raise ValueError("Annual queue must contain original sampling years only")
    if not (data.depth_top_cm.eq(0) & data.depth_bottom_cm.eq(30)).all():
        raise ValueError("Expected 0–30 cm targets")
    for name in ("sample_year", "published_soc_tC_ha", "latitude", "longitude"):
        data[name] = pd.to_numeric(data[name], errors="raise")
    if not ((data.sample_year % 1 == 0) & data.sample_year.between(2017, 2026)).all():
        raise ValueError("Invalid sample year")
    eligible = data[
        (data.sample_year >= 2018)
        & (data.published_soc_tC_ha > 0)
        & np.isfinite(data.published_soc_tC_ha)
        & data.latitude.between(-80, 84)
        & data.longitude.between(-180, 180)
        & data.forest_inventory_flag.astype(str).str.lower().eq("false")
        & data.source_dataset_id.eq(source_dataset)
    ].copy()
    # Greedy geographic dispersion. This is for acquisition testing, not training.
    eligible = eligible.sort_values(["sample_year", "profile_id"]).reset_index(drop=True)
    if eligible.empty:
        raise ValueError("No review candidates satisfy the pilot filter")
    remaining = set(eligible.index)
    chosen = []
    while remaining and len(chosen) < limit:
        if not chosen:
            i = min(remaining)
        else:
            def minimum_distance(i):
                r = eligible.loc[i]
                lat = np.radians(r.latitude)
                return min((r.latitude - eligible.loc[j].latitude) ** 2 +
                           ((r.longitude - eligible.loc[j].longitude) * np.cos(lat)) ** 2
                           for j in chosen)
            i = max(sorted(remaining), key=minimum_distance)
        chosen.append(i)
        remaining.remove(i)
    result = eligible.loc[chosen].copy()
    result["imagery_year"] = result.sample_year.astype(int) - 1
    return result


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def collect_quarter(client, geom, window, directory, max_cloud, max_scenes):
    # Import the shared Module 1-compatible acquisition tools only when needed.
    import rasterio
    from copernicus_client import eligible, utc, SOURCE, COLLECTION
    from satellite_features import local, FEATURES
    quarter, start, end = window
    errors = []
    scenes = client.catalog(geom, start, end)
    directory.mkdir(parents=True, exist_ok=True)
    for scene in list(eligible(scenes, max_cloud))[:max_scenes]:
        timestamp = utc(scene["properties"]["datetime"])
        if not start <= timestamp <= end:
            continue
        path = directory / "scene.tif"
        try:
            evidence = client.retrieve(geom, scene, path, max_cloud=max_cloud)
            spectral, clear = local(path, geom)
            if not np.isfinite([spectral[k] for k in FEATURES]).all() or not .7 <= clear <= 1:
                raise ValueError("Invalid spectral feature or valid-pixel fraction")
            return dict(quarter=quarter, status="MATCHED", scene_id=scene["id"],
                        scene_datetime=timestamp.isoformat(), clear_fraction=clear,
                        scene_cloud_cover=scene["properties"]["eo:cloud_cover"],
                        satellite_source=SOURCE, satellite_collection=COLLECTION,
                        image_path=str(path.relative_to(directory.parents[2])),
                        **spectral, **evidence)
        except (ValueError, rasterio.errors.RasterioError) as exc:
            errors.append(str(exc))
            path.unlink(missing_ok=True)
    return dict(quarter=quarter, status="NO_USABLE_SCENE", errors=errors[:max_scenes])


def run(args):
    if not 1 <= args.limit <= 20 or not 1 <= args.max_scenes <= 10:
        raise ValueError("Pilot limit must be 1–20 and max-scenes must be 1–10")
    if not 0 <= args.max_cloud <= 100:
        raise ValueError("Cloud threshold must be 0–100")
    selected = select_candidates(args.input, args.limit, args.source_dataset)
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(input_sha256=digest(args.input), feature_version=FEATURE_VERSION,
                  code_sha256=digest(Path(__file__)), client_sha256=digest(BASE / "copernicus_client.py"),
                  feature_sha256=digest(BASE / "satellite_features.py"), source_dataset=args.source_dataset,
                  max_scenes_per_quarter=args.max_scenes, max_cloud=args.max_cloud, limit=args.limit,
                  valid_scl_classes=[4, 5], minimum_clear_fraction=.7,
                  note="Exploratory point support only; annual features are not compatible with exact-date trainer.")
    cfgpath = args.out / "configuration.json"
    if cfgpath.exists() and json.loads(cfgpath.read_text(encoding="utf-8")) != config:
        raise ValueError("Output directory belongs to different settings; choose a new --out")
    write_json(cfgpath, config)
    selected.to_csv(args.out / "pilot_queue.csv", index=False)
    print(selected[["profile_id", "sample_year", "imagery_year", "latitude", "longitude"]].to_string(index=False))
    print(f"Pilot selected {len(selected)} profiles; at most {4*len(selected)} catalog windows "
          f"and {4*len(selected)*args.max_scenes} Process API requests, excluding retries.")
    if not args.run:
        print("DRY RUN: no Copernicus calls. Queue is not a training dataset.")
        return
    import requests
    from copernicus_client import Client
    from satellite_features import support, FEATURES
    client = Client()
    quarters_rows, annual_rows = [], []
    for row in selected.to_dict("records"):
        fid = row["profile_id"]
        key = hashlib.sha256(fid.encode()).hexdigest()[:20]
        geom = support({**row, "support_type": "POINT"})
        results = []
        for window in quarters(row["sample_year"]):
            q, start, end = window
            directory = args.out / "evidence" / key / f"Q{q}"
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint = directory / "result.json"
            if checkpoint.exists():
                result = json.loads(checkpoint.read_text(encoding="utf-8"))
            else:
                try:
                    result = collect_quarter(client, geom, window, directory, args.max_cloud, args.max_scenes)
                except requests.RequestException as exc:
                    raise RuntimeError("Copernicus request interrupted. Check local authentication/quota and rerun to resume.") from exc
                result.update(profile_id=fid, imagery_year=row["imagery_year"],
                              window_start=start.isoformat(), window_end=end.isoformat())
                write_json(checkpoint, result)
            print(f"{fid} Q{q}: {result['status']}", flush=True)
            results.append(result)
            quarters_rows.append(result)
        matched = [x for x in results if x["status"] == "MATCHED"]
        if len(matched) >= 3:
            annual = {f"annual_median_{k}": float(np.median([r[k] for r in matched])) for k in FEATURES}
            state = "EXPLORATORY_FEATURES_AVAILABLE"
        else:
            annual, state = {}, "INSUFFICIENT_QUARTERS"
        annual_rows.append({**row, **annual, "matched_quarters": len(matched),
                            "pilot_status": state, "feature_version": FEATURE_VERSION,
                            "training_status": "NOT_TRAINING_READY"})
        pd.DataFrame(quarters_rows).to_csv(args.out / "quarter_results.csv", index=False)
        pd.DataFrame(annual_rows).to_csv(args.out / "annual_review.csv", index=False)
    print("Finished exploratory acquisition. No model was trained.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--source-dataset", default="ctb0020", help="Initial pilot source: Brazil crop-residue study; land cover unverified")
    p.add_argument("--max-cloud", type=float, default=25)
    p.add_argument("--max-scenes", type=int, default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
