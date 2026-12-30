# GreenLedger — Initial Characterization and Satellite Fusion

Standalone research update. Do not overwrite D:\GL. No credentials, test rasters, trained weights or fabricated research results included.

## Install
Use a Python 3.11/3.12 environment on your internet-connected Windows PC:
```
cd /d D:\GreenLedger_Fusion_Initial_Update
python -m pip install -r requirements.txt
python -m unittest test_pipeline
```

## A. Acquire real satellite features now
The bundled NEON Periodic data contains 442 single-core concentration samples (77 agriculture). These are not SOC stocks. Run:
```
python fuse_satellite.py --scope agricultural --limit 5
python fuse_satellite.py --scope agricultural
python fuse_satellite.py --scope all
```
The first command is a live pilot, not a simulated run. It uses public Earth Search v1 Collection 1 (`sentinel-2-c1-l2a`), B02/B03/B04/B08 and SCL. It searches the 60-day interval ending on the sample date; examines up to 15 of 30 returned scenes, ranked by scene-wide cloud cover then recency; uses a 30 m point buffer and 10 m grid; retains land SCL classes 4 and 5 with >=70% valid coverage and >=5 valid pixels. Nearest-neighbor resampling is used for all bands, including SCL; reflectance conversion uses asset scale and offset metadata. This differs from the legacy extractor's SCL rules: use the same extractor in any future training and deployment. Indices are calculated on scaled reflectance, TGI is the normalized coefficient expression g-0.39r-0.61b. The 30 m support represents an approximate local area around a reported sampling location, not a farm boundary. A candidate may fail because of catalogue coverage, clouds or network errors. No Copernicus credentials needed. `--retry-failed` retries rejected candidates; `--limit` limits new attempts. `--dry-run` prepares the queue without acquiring imagery. Use a different `--out` if input/config changes. If live acquisition fails, `rejected.csv` reports why. To finalize existing successful results without network, add `--finalize-only` and use the same scope and output.

Outputs per scope under `outputs/`: `matched.csv`, `rejected.csv`, `candidate_queue.csv`, `configuration.json`, `summary.json`, `fusion.csv` (full provenance; includes compatible stock training fields for stock scope), `model_input.csv` (identifiers, feature values, target), `fusion_manifest.json` (hashes, predictor whitelist and target unit). Do not include lab measurement fields in model predictors. Compute target-derived spatial neighbor features inside each training fold, not on the entire dataset. Hold out sites or spatial blocks; never randomly split repeated plots across folds. Local manifest mode is for previously downloaded calibrated rasters; it does not verify remote provenance and is not counted as live acquisition. The included test uses temporary synthetic pixels only, not published results.

## B. NEON Initial Characterization preprocessing
Download the official DP1.10047.001 RELEASE-2024 Expanded archive (all sites and years):
https://data.neonscience.org/data-products/DP1.10047.001/RELEASE-2024
DOI https://doi.org/10.48443/r517-kg13
The periodic archive is a different product. The initial archive has not been supplied to this development environment.
Optionally use `download_initial.py` (requires neonutilities and a NEON token if the installed package supports it; manual download is the preferred route).

1. Copy the archive into the package directory. Inspect it:
```
python prepare_initial.py "NEON_initial.zip"
```
This reads nested site-month zip files or a directory and creates `outputs/initial/schema_report.json` and `variables_reference.csv`.
2. Review the dictionary against `initial_config_template.json`, copy it to `initial_config.json`, and set the exact field names and units. The template deliberately requires explicit confirmation of organic-carbon (not total carbon), fine-earth density (g/cm3), and whether 0 cm is the mineral or soil surface. `bulkDensThirdBar` is the documented clod density option; review its dry mass / reference volume definition in the variables file. Dates are collection dates, not lab analysis dates. Correct sample keys if required by the actual release. No unverified aliases or automatic substitutions are used. Nonblank dataQF values are excluded by default; only add documented acceptable values.
3. The five tables are joined by pitID, horizonID, and the documented biogeochemistry/particle-size sample ID plus code. Ambiguous alternate measurements are rejected rather than averaged. Layers must cover all 0–30 cm without gaps or overlaps. Layers intersecting 30 cm are clipped. Missing bulk density is not imputed.
4. Supply `coarse_evidence.csv` and `pit_locations.csv`, using the provided header-only templates and actual documented observations. Coarse volume must represent all >2 mm fragments; if the archive provides that exact field, configure `verified_total_coarse_volume_field` and confirm its definition instead. Do not use mass percent as volume percent. The optional 2–20 mm mass-to-volume calculation requires a documented >20 mm volume and an explicit rock density assumption; the resulting stock is marked DERIVED_FRAGMENT_VOLUME and excluded from primary matching. Do not fill missing >20 mm values with zero. For positions, supply actual pit coordinates and uncertainty from the documented location metadata; alternatively explicitly map confirmed pit-level fields in config. Do not substitute plot centroids. For stock-only processing, locations may be omitted; such profiles cannot enter satellite matching.
5. Run:
```
python prepare_initial.py "NEON_initial.zip" --config initial_config.json --coarse coarse_evidence.csv --locations pit_locations.csv
```
If verified fields are mapped directly, omit the corresponding sidecar argument. Outputs: `stock_layers.csv`, `stock_profiles.csv`, `stock_satellite_candidates.csv`, `rejected_profiles.csv`, `summary.json`. Candidate selection requires sampling on/after 2017-04-01 and documented coordinate uncertainty <=30 m. The strict filter may yield few or zero candidates; review the evidence rather than relaxing requirements just to get results.
6. Only after candidates exist:
```
python fuse_satellite.py --scope stock --profiles outputs/initial/stock_satellite_candidates.csv --limit 5
python fuse_satellite.py --scope stock --profiles outputs/initial/stock_satellite_candidates.csv
```
The output `outputs/stock/fusion.csv` uses the original Operational Update stock schema; do not use concentration files in its stock trainer. Check feature extraction consistency and validate real-data site groups before deploying. No production GreenLedger files have been modified.

## What to send back
Upload the NEON Initial archive itself (I can inspect the schema and assist with provenance fields). Also upload `outputs/agricultural` or `outputs/all` once the acquisition has run. If the pilot fails, send `rejected.csv`. Do not send passwords or API tokens.

## Sources
- NEON product: https://data.neonscience.org/data-products/DP1.10047.001/RELEASE-2024
- NEON quick start guide (table joins and pit coordinate description): https://data.neonscience.org/api/v0/documents/quick-start-guides/NEON.QSG.DP1.10047.001v1?fallback=html&inline=true
- NEON user guide rev D (bulk density, coarse fragments): https://data.neonscience.org/api/v0/documents/NEON_SPC_userGuide_vD
- Earth Search collection and scale/offset: https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md
- Periodic concentration data supplied by the user: DOI https://doi.org/10.48443/8w7d-dk04

## Verification and limitations
Three automated tests exercise nested-archive parsing, 0–30 cm integration, missing fragment evidence and gap rejection, mass-to-volume math, local raster feature extraction, fusion output and checkpoint recovery. The inputs for tests are isolated fixtures. Live Earth Search calls and real Initial Characterization schema compatibility are not tested here. No real satellite-derived feature rows or measured-stock predictions are claimed. The stock target is calculated from measured properties, not a laboratory measurement of stock itself. Neither dataset proves farm-level prediction accuracy in India or carbon-credit eligibility. SAM/SILVIA is not part of this acquisition update; independent mask validation remains separate.
