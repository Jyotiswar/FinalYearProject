# GreenLedger — Copernicus daily monitoring and historical research update

This is a **source overlay** for your existing `D:\GL` installation with
`GreenLedger_Operational_Update` already installed. Back up the project, stop
all existing terminals, then extract directly into `D:\GL`. This ZIP has no
farm database, saved farmer records, SAM weights, credentials, or trained SOC
model. It replaces Module 1 and the indicated research/dashboard source files,
so back up any local modifications first.

## 1. Dependencies and credentials

Open Command Prompt (`cmd.exe`), not PowerShell, and run:

```
cd /d D:\GL
module1\.venv\Scripts\python.exe -m pip install -r research\copernicus\requirements.txt
```

If your Module 1 runs in an activated Conda environment, use its `python`
instead. Do not reinstall PyTorch/SAM if already working. The new code expects
Shapely 2, numpy, pandas, rasterio, pyproj, requests and python-dotenv in the
Module 1 environment. The existing research/dashboard environment must retain
the CatBoost and other dependencies from the Operational Update.

Set `CDSE_CLIENT_ID` and `CDSE_CLIENT_SECRET` locally using your existing
Copernicus OAuth client. The scripts also read `D:\GL\.env` and
`D:\GL\module1\.env` if present. Never upload credentials or commit `.env`.
The `SAM_CHECKPOINT` environment variable can point to your existing ViT-H
checkpoint if it is not at `module1\models\sam_vit_h_4b8939.pth`.

If you do not use `module1\.venv`, set `GREENLEDGER_PYTHON` to the FULL PATH
of your existing Python executable. For Task Scheduler use a persistent
Windows user environment variable, not only a temporary `set` command.

## 2. Live farm monitoring

Start Module 0 (database-backed registry) first. Keep it available while
monitoring. Start Module 2 and dashboard as usual if desired.

From the project directory:

```
module1\.venv\Scripts\python.exe module1\daily_monitor.py --dry-run
module1\.venv\Scripts\python.exe module1\daily_monitor.py --farm-id FARM_20260901064832716171
```

The first command queries the real CDSE catalogue without downloading imagery,
writing an observation, or running SAM. The second tries one registered farm.
The example ID is your previously registered Maidan polygon; substitute another
registered ID if needed. Run for all farms:

```
DAILY_MONITOR.bat
```

This logs to `module1\data\observations\monitoring\launcher.log`. With a
custom `GREENLEDGER_OBSERVATION_DIR`, JSON status/evidence use that directory.

Choose ONE automation method:

- **Windows Task Scheduler (08:00 local time):** double click
  `INSTALL_DAILY_TASK.bat`, then test with
  `schtasks /run /tn "GreenLedger Daily Monitor"`.
  It uses StartWhenAvailable and ignores overlapping scheduled instances.
  The computer must be available, authenticated, online and Module 0 reachable.
  It does not automatically start Module 0 or wake a powered-off computer.
  To remove: `schtasks /delete /tn "GreenLedger Daily Monitor" /f`.
- **Existing continuous launcher:** your `START_GREENLEDGER.bat` calls
  `module1.py --scheduler`, which now delegates to the new monitoring code,
  runs an initial check, and repeats at `S2_CHECK_INTERVAL_HOURS` (24 default).
  Do not also register the Task Scheduler job if you choose this mode.

The manual `check_farm` function uses the same code and lock. Registered
polygons only: CSV point demos are not automatically monitored. A genuine SAM
checkpoint is required for scheduled segmentation; no fallback is labelled SAM.
New farms are picked up at the next cycle or can be checked manually.

Each cycle reads existing observation history from Module 0, checks the
catalogue for newer acquisitions, attempts up to 10 eligible timestamps in
newest-first order, and downloads only candidates. It records one successful
newest usable acquisition per farm per cycle; it is not a full backfill.
Quality gate: catalogue cloud cover <=25% by default, >=70% valid polygon land
pixels (SCL 4/5), >=5 valid pixels, finite reflectance and defined indices.
Bad candidates are skipped. Duplicate scene IDs or non-newer acquisition
timestamps are not processed. The OS file lock prevents overlapping updated
monitor processes. DB uniqueness is the final guard for concurrent external
writers. No new image means no new observation. Failed catalogue/API requests
are reported rather than represented as clear imagery. A failed scene may be
retried on later cycles.

Outputs:
- `module1\data\observations\monitoring\last_run.json`
- `module1\data\observations\monitoring\farms\<FARM_ID>.json`
- `module1\data\observations\monitoring\history.jsonl`
- Timestamped TIFF and adjacent JSON evidence in `satellite\<FARM_ID>\`
- Module 0 existing observation history, and Module 1 segmentation outputs
  for the dashboard (existing operational path).

The Sentinel Hub Process API selects by time and AOI, not exact product ID.
Requests use a narrow +/-1 second window around the catalogue acquisition;
the selected catalogue ID is a reference, not proof of an exclusive source
tile. A request can mosaic coincident tiles. Request window and hashes are
recorded. An acquisition can fail if catalogue and processing timestamps differ.
The 10 m grid is aligned in UTM; oversized AOIs need tiled processing, not
silent resolution degradation. Check local logs if these guards reject a farm.

## 3. Historical Copernicus matching

The research subfolder includes the previous NEON datasets and preprocessing,
with the matcher now using **Copernicus instead of Earth Search**. The training
and live feature extraction use the same spectral definitions, 10 m grid,
nearest-neighbor resampling, reflectance units and SCL 4/5 validity rule.
The daily monitor gives SAM at least 64x64 pixels of context but only the
polygon contributes to research features.

```
cd /d D:\GL
module1\.venv\Scripts\python.exe research\copernicus\fuse_satellite.py --scope agricultural --limit 5
module1\.venv\Scripts\python.exe research\copernicus\fuse_satellite.py --scope agricultural
module1\.venv\Scripts\python.exe research\copernicus\fuse_satellite.py --scope all
```

Alternatively double click `TRAINING_SATELLITE_PILOT.bat` for the five-row test.
The supplied candidates are 442 NEON concentration records, 77 agricultural.
Acquisition searches the 60 full days preceding the sample date, excluding
the sampling day because exact soil sampling time is unknown. It selects the
newest usable candidate among up to 20 eligible timestamps. A candidate may
be rejected. HTTP failures stop the run without marking all remaining samples
failed. Rerun to resume; `--retry-failed` retries rejected profiles. Do not
change the source CSV/settings inside an existing output folder.

Outputs in `research\copernicus\outputs\agricultural` or `all`: matched.csv,
rejected.csv, configuration.json, fusion.csv, model_input.csv,
fusion_manifest.json and summary.json. Upload these output folders after
execution. Pilot and full runs use the same output folder and checkpoint.

## 4. NEON Initial Characterization and SOC stock

The initial-characterization archive was not supplied. Download Expanded
DP1.10047.001 (RELEASE-2024), or upload the archive for inspection. The
preprocessor is bundled, and requires confirmed horizon/depth units,
fine-earth bulk density, organic carbon, total coarse-fragment volume and
pit-level coordinates with documented uncertainty. Derived coarse-fragment
volume is separately identified and not included in the primary stock benchmark.

```
module1\.venv\Scripts\python.exe research\copernicus\prepare_initial.py "D:\NEON_initial.zip" --out research\copernicus\outputs\initial
```

This is a schema inspection. Review `initial_config_template.json`,
`coarse_evidence_template.csv` and `pit_locations_template.csv` against
the real source; then pass `--config`, `--coarse`, `--locations` as appropriate.
Do not mark definitions confirmed without examining the original documentation.

Only after an eligible measured-stock CSV exists:

```
module1\.venv\Scripts\python.exe research\copernicus\fuse_satellite.py --scope stock --profiles research\copernicus\outputs\initial\stock_satellite_candidates.csv
dashboard\.venv\Scripts\python.exe research\train_measured.py research\copernicus\outputs\stock\fusion.csv --support POINT
```

The stock model is kept distinct from concentration models. The trainer requires
at least 60 matched measurements and 10 spatial groups; with site IDs present
it holds out whole sites. These software minima are not scientific sufficiency.
The updated dashboard blocks legacy weights that do not carry the new
`CDSE_LAND_10M_V1` feature version. It computes predictions on demand from
compatible newly trained model artifacts. A POINT prediction is contextual only,
not a farm mean. Do not infer daily sequestration or official credits from NDVI
or prediction changes. Representative repeated soil observations and independent
Indian validation are needed for farm-level carbon change and geographical transfer.

## 5. Tests and limits

Run from `research\copernicus`:
```
python -m unittest -v test_pipeline test_daily
```

Five tests passed in the build environment: stock-profile horizon integration
and gap rejection, fragment conversion, local raster fusion/checkpoint resume,
newer observation and duplicate prevention, historical temporal bounds.
Python syntax compilation passed. Tests use temporary fixtures (no fixture
metrics or fake model weights are packaged). Live CDSE access, SAM inference,
Task Scheduler registration and full dashboard browser integration have not
been exercised here. Actual SOC model training awaits the measured-stock
dataset and real satellite results.

Official API documentation:
https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S2L2A.html
https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/ApiReference.html
https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Process.html
