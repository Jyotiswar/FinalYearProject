from __future__ import annotations
import argparse, json, re
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from greenledger_asset.observations import fetch_farm, fetch_observations, normalize_observation
from greenledger_asset.asset import build_carbon_asset
from greenledger_asset.ndvi import render_ndvi_png


BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
STATIC = BASE / "static"
MODULE0_URL = "http://127.0.0.1:8000"
app = FastAPI(title="GreenLedger Carbon Asset Dashboard", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def safe_id(farm_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",farm_id): raise HTTPException(400,"Invalid farm ID")
    return farm_id

def baseline_inputs(farm_id):
    p = DATA / "farms" / safe_id(farm_id) / "baseline_evidence.json"
    if not p.exists(): return {}
    return json.loads(p.read_text(encoding="utf-8"))


def validation_metrics():
    try:
        from greenledger_asset.operational import validation
        return validation()
    except Exception as e:
        return {"available":False,"reason":f"Measured model unavailable: {type(e).__name__}"}


def ensure_ndvi_png(farm_id):
    d = DATA / "farms" / safe_id(farm_id)
    npy = d / "ndvi.npy"
    png = d / "ndvi.png"
    if npy.exists() and (not png.exists() or npy.stat().st_mtime > png.stat().st_mtime):
        render_ndvi_png(npy, png)
    return png if png.exists() else None

@app.get("/api/asset/{farm_id}")
def api_asset(farm_id: str):
    safe_id(farm_id)
    try:
        farm = fetch_farm(MODULE0_URL, farm_id)
        observations = fetch_observations(MODULE0_URL, farm_id)
    except Exception as e:
        raise HTTPException(502, f"Module 0 API unavailable: {e}")
    try:
        from greenledger_asset.operational import assess
        assessment=assess(farm_id,farm,observations)
    except Exception as e:
        assessment={"limitations":[f"Measured model assessment unavailable: {type(e).__name__}"]}
    try: baseline=baseline_inputs(farm_id)
    except (ValueError,OSError): baseline={}
    return build_carbon_asset(farm_id,farm,observations,assessment=assessment,
                              baseline=baseline,baseline_dir=DATA/"farms"/farm_id)

@app.get("/api/observations/{farm_id}")
def api_observations(farm_id: str):
    safe_id(farm_id)
    try:
        obs = fetch_observations(MODULE0_URL, farm_id)
    except Exception as e:
        raise HTTPException(502, f"Module 0 API unavailable: {e}")
    return sorted([normalize_observation(x) for x in obs if x.get("satellite_collection")=="sentinel-2-l2a" and x.get("scene_id")],key=lambda x:str(x["date"]))

@app.get("/api/validation")
def api_validation():
    return validation_metrics() or {"available": False}

@app.get("/api/validation/points")
def api_validation_points():
    try:
        from greenledger_asset.operational import points
        return points()
    except Exception:
        return []

@app.get("/api/history/{farm_id}")
def api_history(farm_id: str):
    safe_id(farm_id)
    p=BASE.parent/"research"/"results"/"farm_history"/farm_id/"history.json"
    if not p.exists(): return {"monthly":[],"annual":[]}
    return json.loads(p.read_text(encoding="utf-8"))

@app.get("/api/ndvi/{farm_id}.png")
def api_ndvi(farm_id: str):
    p = ensure_ndvi_png(farm_id)
    if not p: raise HTTPException(404, "No real polygon-clipped NDVI array found for this farm.")
    return FileResponse(p, media_type="image/png")

@app.get("/dashboard/{farm_id}", response_class=HTMLResponse)
def dashboard(farm_id: str):
    safe_id(farm_id)
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    return html.replace("__FARM_ID__", farm_id)

if __name__ == "__main__":
    import uvicorn
    ap=argparse.ArgumentParser(); ap.add_argument("--module0",default="http://127.0.0.1:8000"); ap.add_argument("--host",default="127.0.0.1"); ap.add_argument("--port",type=int,default=8010)
    a=ap.parse_args(); MODULE0_URL=a.module0
    uvicorn.run(app,host=a.host,port=a.port)
