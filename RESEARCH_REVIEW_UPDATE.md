# GreenLedger — reviewer-response implementation update

This patch targets the repository root (not the duplicate Green_Ledger-main folder).
It preserves the existing registered-farm, SAM and SILVIA architecture. It does not
include credentials, checkpoint weights, soil archives, or any trained stock model.

## Safe installation (Windows CMD)

From D:\GL - Copy with the virtual environment active, save the supplied patch in
the project root. Review/backup local modifications first.

```bat
git status --short
git apply --check greenledger_review_update.patch
git apply greenledger_review_update.patch
python -m pip install -r research\requirements-validation.txt
python -m unittest discover -s research\tests -v
python research\benchmark_concentration.py
```

Do not run the second git apply if the check fails. Send the failure output;
the local source may differ from GitHub. Do not use --force or overwrite your
SAM checkpoint. Keep the .env file local. The repository has a tracked module1/.env;
if it contains real credentials, rotate them and remove the tracked file before
pushing again. No credentials are included in this update.

## Actual result from existing NEON matched data

77 independent profile IDs, six US sites, one Sentinel-2 scene per sample,
prior 1–19 days. Target: laboratory organic carbon concentration (percent),
NOT 0–30 cm stock. Git normalized the CSV line endings, so the original
manifest hash was checked by restoring CRLF as well as actual file SHA-256.

Leave-one-site-out, fixed model settings, no target-derived neighbors:

| Model | MAE (percentage points) | RMSE (percentage points) | R² |
|---|---:|---:|---:|
| Mean | 0.619 | 0.752 | -0.582 |
| Ridge | 0.680 | 0.814 | -0.855 |
| Random Forest bands only | 0.630 | 0.742 | -0.539 |
| Random Forest bands + indices | 0.685 | 0.802 | -0.800 |

All negative R²: insufficient generalization to held-out sites; report this
honestly. CatBoost/XGBoost/LightGBM absent in the execution environment; rerun
after installing requirements. Outputs in research/results/concentration_exploratory/
include all held-out predictions, per-site results, comparison figure and manifest.
No deployment model exported. Do not claim stock or carbon-change accuracy.

## 1. Segmentation comparison

Start your existing Module 0 API. Get registered farm and scene IDs using:
http://127.0.0.1:8000/api/farms and /api/farms/{farm_id}/observations.
Export an existing scene without writing to Module 0 or overwriting live NDVI:
```bat
python research\export_segmentation.py --farm-id YOUR_FARM_ID --scene-id YOUR_SCENE_ID --out research\results\segmentation_predictions
```
Actual SAM checkpoint must be available. Existing SAM/SILVIA parameters remain in
module1/module1.py. Operational SILVIA now calculates spectral indices from raw
reflectance; RGB enhancement is used for SAM, not red/NIR ratios. Re-export all
test scenes using this corrected version. Evidence GeoTIFF bands:
1 NDVI threshold (>=0.1), 2 unfiltered RGB SAM union (class-agnostic), 3 SILVIA
voted mask union, 4 valid farm pixels (SCL 4/5, finite reflectance).
Tags record checkpoint/code hash and configuration. The raw SAM union is an
explicit class-agnostic baseline, not a trained vegetation classifier.

Create independent binary vegetation reference masks using contemporaneous
higher-resolution imagery or independent manual interpretation with a documented
protocol. Use 0 nonvegetation, 1 vegetation, 255 ignore/uncertain. Reference TIFF
must have exactly the same CRS, affine grid, dimensions as the corresponding
prediction. Do not use NDVI/SAM/SILVIA output as ground truth. Select farms into
development/test groups before tuning; keep test groups untouched. Start with
several independent farms and dates, not multiple copies of one farm. Save
research/segmentation_manifest_template.csv as segmentation_manifest.csv,
fill scene_id, group_id (farm/site), prediction_tif, label_tif, label_source,
split (test or development). Paths relative to manifest or absolute.
```bat
python research\evaluate_segmentation.py segmentation_manifest.csv --out research\results\segmentation
```
Produces per-scene/group and pooled IoU, Dice, precision, recall; undefined
denominators are blank. One group is only a pilot. The benchmark rejects fallback
SAM, mixed pipeline configurations, duplicate label rasters, and mismatched grids.
It cannot independently verify the human provenance statement.

Current SILVIA default: RGB master, Blue and ExG slave roles, fast mode uses the
same RGB SAM proposals for spectral consistency checks. Blue role tests NDVI,
ExG role uses per-image normalized ExG; threshold 0.10 and minimum coverage 0.20.
Filter stability and predicted IoU thresholds are 0.50; area quantiles 1–99;
roundness 0–1 and eccentricity <=1. ALL retains masks overlapping other channel
at IoU >=0.3; ANY concatenates mask lists. These are heuristic choices rather
than established vegetation optimal parameters. Report them; justify via
development-only sensitivity analysis and untouched held-out evaluation.
No claim that SILVIA improves performance until results establish it.

## 2. Historical monitoring

Requires Module 0 running and local CDSE credentials; no SOC model needed.
Plan (no API calls), then explicitly run:
```bat
python research\historical_farm_monitor.py --farm-id YOUR_FARM_ID --start 2025-01-01 --end 2026-01-01
python research\historical_farm_monitor.py --farm-id YOUR_FARM_ID --start 2025-01-01 --end 2026-01-01 --run
```
End exclusive, completed months only. Default 12 catalog windows/36 Process
requests excluding retry or pagination for a 12-month run. Resumable with
per-month raster hash and configuration. Newest eligible clear scene per month,
not monthly average; missing months are explicit. Annual summary is median of
available monthly snapshots and includes coverage counts. No SOC-change inference.
The dashboard reads default history output. A different --out is separate;
to change windows, move/retain the original output and use a fresh directory.
Catalog/Process live operation not exercised in the agent environment.

## 3. Soil harmonization and 0–30 cm model

Do not combine raw LUCAS, NEON, WoSIS or MapBiomas just because they all concern
carbon. Review actual source field definitions and licensing first. The
normalized measurement template research/measured_layers_template.csv requires
documented fine-earth dry bulk density per fine-earth volume, coarse fragment
volume %, organic carbon %, exact sample date, coordinate uncertainty <=30 m,
mineral-soil depth reference, and source references. Layer stock:
SOC_percent × BD_g_cm3 × depth_cm × (1 - coarse_volume_percent/100).
A 1% SOC, 1.3 g/cm³, 30 cm fine-earth sample = 39 tC/ha.
Reject incomplete layers, gaps, overlaps and depth extrapolation.
```bat
python research\prepare_measured_layers.py reviewed_layers.csv --depth 30 --out research\results\stock_candidates
python research\copernicus\fuse_satellite.py --scope stock --profiles research\results\stock_candidates\candidates_0_30cm.csv --out research\results\stock_fusion --dry-run
python research\copernicus\fuse_satellite.py --scope stock --profiles research\results\stock_candidates\candidates_0_30cm.csv --out research\results\stock_fusion
python research\train_measured.py research\results\stock_fusion\fusion.csv --support POINT
```
Use full fusion.csv (not reduced model_input.csv). The template is deliberately
empty; no invented measurements. The --depth 20 option is a distinct dataset
and NOT compatible with the 0–30 trainer. WoSIS older or year-only measurements
remain excluded from this recent strict-date Sentinel-2 branch. The 19-profile
MapBiomas previous-year pilot remains exploratory; no conversion of year into
fake sampling dates. The existing minimum 60 records/10 spatial groups is a
software guard, not proof of sufficient scientific data. More geographically
independent measured samples, including India, are needed.

Trainer repairs missing schema import; requires measured stock, exact 0–30
depth, prior 1–60 days, provenance and clear fraction. Models include mean,
Ridge, Random Forest, XGBoost, LightGBM and CatBoost. ML models compared using
the same outer folds and full feature set; CatBoost ablations include bands,
spectral indices, geometry, neighbors, and combinations. Neighbor targets
are drawn exclusively from the fit set, excluding self, same-day and future
samples. Point geometry is effectively fixed, so polygon-only results should
not be interpreted as farm-boundary evidence. GroupKFold by site or 0.5-degree
cells reduces spatial leakage; nearby cells may still correlate. For paper,
report site/country transfer, block sensitivity and independent India tests
when enough data exists. Temporal feature ablation still requires repeated
pre-sample satellite observations for the same measured profiles, not unrelated
farm histories; no temporal-feature improvement claimed. Calibration is empirical
residual quantile on separate fitting/calibration groups, not a guarantee of 90%
coverage under spatial correlation. Export a separate FIELD model only if
representative field composite labels exist; point model cannot quantify farm stock.

## 4. Dashboard / MRV

```bat
python dashboard\run_dashboard.py
```
Open http://127.0.0.1:8010/dashboard/YOUR_FARM_ID.
The dashboard no longer reads legacy demo SOC values or validation CSVs. Area
uses authoritative GeoJSON properties. A model requires compatible artifacts
and verified file hashes, provenance, scene sidecar hash, field support and
better-than-mean validation for field prediction. POINT contextual estimates
are separate. No stock/change/credit figures are invented when blocked.
A baseline must include matched farm polygon hash, stock depth/support, prior
date, source and locally hashed supporting document. Template fields:
farm_id, geometry_sha256 (canonical sorted compact JSON SHA256 of geometry),
target=SOC_Stock_0_30cm_tC_ha, sampling_design=REPRESENTATIVE_FIELD_COMPOSITE,
stock_basis=FIXED_DEPTH_0_30_CM, soc_tC_ha, sample_date, source_reference,
document (relative to dashboard/data/farms/<id>), document_sha256.
Save only real baseline evidence as baseline_evidence.json under that folder.
Stock difference × geodesic area × 44/12 is a signed fixed-depth model-based
CO2 equivalent difference, NOT net verified removal or official credit.
Prediction residual uncertainty is not propagated as change uncertainty.
Greenness score is unitless max(0, NDVI) ×100. Old coefficient-based amounts
(5.5, 2.5, 1.8) were heuristics, not physical or certified rates. No legacy
estimated carbon amount is surfaced as an issued credit.

## 5. Paper revision checklist

- Merge overlapping related work/literature review; identify the integration
  contribution, not invented novelty for SAM or CatBoost.
- Document true spectral inputs, mask generation/voting, thresholds,
  source IDs/units, sampling support, folds, seeds, model versions, file hashes.
- Report the concentration experiment in a clearly labelled exploratory subsection
  (negative R² included); leave stock prediction results absent until measured
  stock experiments are completed.
- Add the independent segmentation comparison and full measured stock comparative
  and ablation tables only once run; retain unfavorable results.
- Distinguish vegetation area/greenness, point/field SOC stock prediction, signed
  fixed-depth stock change, and externally verified program issuance.
- State remaining geographic transfer, soil-depth mismatch, calibration,
  temporal-history, field-scale, and equivalence-of-soil-mass limitations.

No manuscript claims of improved SAM/SILVIA, stock accuracy or verified credits
are supported by this patch alone.

## Tests in the agent environment

Nine focused unit tests passed; dashboard route smoke test with fixture data,
Python syntax compilation, JS syntax check, and historical monitor dry-run
also passed. No real SAM GPU inference, remote CDSE calls, full stock model
training or browser-based dashboard verification was done here. The CatBoost,
XGBoost, LightGBM, rasterio and local SAM checkpoint were unavailable.
