"""
app.py - Farmer carbon-estimation form for GreenLedger (runs beside Module 0 / Module 1).

Run:   python -m uvicorn app:app --port 8100        (from the carbon_estimator folder)
Open:  http://127.0.0.1:8100

Env:   MODULE0_URL   base URL of Module 0 (default http://127.0.0.1:8000)

Module 0 is used only to pick a registered farm, read its area and read the latest NDVI
observation as supporting context. If Module 0 is unreachable, the form still works with
manual farm name and area. NDVI is shown as evidence only; it is never used to compute SOC.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from soc_calc import SoilTest, estimate, evidence_hash, test_to_dict

log = logging.getLogger("carbon_estimator")
logging.basicConfig(level=logging.INFO)

MODULE0_URL = os.environ.get("MODULE0_URL", "http://127.0.0.1:8000").rstrip("/")
DB_PATH = Path(__file__).with_name("carbon_estimates.db")
app = FastAPI(title="GreenLedger Carbon Estimator")


# ---------- storage ----------
def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS estimates(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, farm_id TEXT, farm_name TEXT,
        evidence_hash TEXT, record_json TEXT)""")
    return con


# ---------- Module 0 helpers (best effort; field names are not assumed) ----------
def m0_get(path: str):
    try:
        with urllib.request.urlopen(f"{MODULE0_URL}{path}", timeout=5) as r:
            return json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        log.warning("Module 0 %s unavailable: %s", path, e)
        return None


def first(d: dict, keys: tuple):
    for k in keys:
        if isinstance(d, dict) and d.get(k) not in (None, ""):
            return d[k]
    return None


def find_ndvi(obj) -> Optional[float]:
    """Find a mean-NDVI-like number anywhere in an observation record."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "ndvi" in k.lower() and "mean" in k.lower() and isinstance(v, (int, float)):
                return float(v)
        for v in obj.values():
            r = find_ndvi(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_ndvi(v)
            if r is not None:
                return r
    return None


class SoilIn(BaseModel):
    date: str
    soc_percent: float
    bulk_density: float
    depth_cm: float = 30
    coarse_fragments_pct: float = 0
    n_samples: int = 0
    soc_sd_percent: Optional[float] = None


class EstimateIn(BaseModel):
    farm_id: Optional[str] = None
    farm_name: str
    area_ha: float
    baseline: SoilIn
    current: SoilIn
    management: dict = {}


def _dump(m: BaseModel) -> dict:
    """Works with both pydantic v1 (.dict) and v2 (.model_dump)."""
    return m.model_dump() if hasattr(m, "model_dump") else m.dict()


# ---------- API ----------
@app.get("/api/farms")
def farms():
    data = m0_get("/api/farms")
    if data is None:
        return {"module0": False, "farms": []}
    items = data if isinstance(data, list) else first(data, ("farms", "items", "data")) or []
    out = []
    for f in items:
        out.append({"id": first(f, ("farm_id", "id")),
                    "name": first(f, ("farm_name", "name")) or str(first(f, ("farm_id", "id"))),
                    "area_ha": first(f, ("area_ha", "area_hectares", "hectares", "area"))})
    return {"module0": True, "farms": out}


@app.get("/api/farm-context/{farm_id}")
def farm_context(farm_id: str):
    farm = m0_get(f"/api/farms/{farm_id}") or {}
    obs = m0_get(f"/api/farms/{farm_id}/observations/latest")
    return {"area_ha": first(farm, ("area_ha", "area_hectares", "hectares", "area")),
            "mean_ndvi": find_ndvi(obs) if obs else None,
            "observation_found": bool(obs)}


@app.post("/api/estimate")
def make_estimate(body: EstimateIn):
    base, cur = SoilTest(**_dump(body.baseline)), SoilTest(**_dump(body.current))
    result = estimate(body.area_ha, base, cur)
    if result["status"] == "INSUFFICIENT DATA":
        return JSONResponse(result, status_code=422)

    ctx = farm_context(body.farm_id) if body.farm_id else {}
    record = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "farm": {"id": body.farm_id, "name": body.farm_name, "area_ha": body.area_ha},
        "inputs": {"baseline": test_to_dict(base), "current": test_to_dict(cur),
                   "management": body.management, "data_source": "farmer-reported"},
        "satellite_context": {"mean_ndvi": ctx.get("mean_ndvi"),
                              "note": "Vegetation evidence only; not used to compute SOC."},
        "result": result,
    }
    record["evidence_sha256"] = evidence_hash(record)
    con = db()
    cur_ = con.execute("INSERT INTO estimates(created_at,farm_id,farm_name,evidence_hash,record_json)"
                       " VALUES(?,?,?,?,?)",
                       (record["generated_at"], body.farm_id, body.farm_name,
                        record["evidence_sha256"], json.dumps(record)))
    con.commit()
    record["id"] = cur_.lastrowid
    con.close()
    return record


@app.get("/api/estimates")
def list_estimates():
    con = db()
    rows = con.execute("SELECT id,created_at,farm_name,evidence_hash FROM estimates "
                       "ORDER BY id DESC LIMIT 50").fetchall()
    con.close()
    return [{"id": r[0], "created_at": r[1], "farm_name": r[2], "evidence_sha256": r[3]} for r in rows]


@app.get("/api/estimates/{eid}")
def get_estimate(eid: int):
    con = db()
    row = con.execute("SELECT record_json FROM estimates WHERE id=?", (eid,)).fetchone()
    con.close()
    if not row:
        raise HTTPException(404, "Estimate not found")
    rec = json.loads(row[0])
    rec["id"] = eid
    return rec


# ---------- page ----------
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GreenLedger - Carbon estimate</title>
<style>
:root{--bg:#f2f5f1;--ink:#1b2420;--mute:#5b675f;--rule:#d3dad2;--accent:#1d6b48;--warn:#9a5b00;--card:#fff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.5 "Segoe UI",system-ui,sans-serif}
header{padding:28px 20px 8px;max-width:1100px;margin:auto}
h1{font:600 28px/1.2 Georgia,serif;margin:0 0 6px}header p{margin:0;color:var(--mute);max-width:60ch}
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:24px;max-width:1100px;margin:auto;padding:16px 20px 60px}
@media(max-width:860px){main{grid-template-columns:1fr}}
fieldset{background:var(--card);border:1px solid var(--rule);border-radius:6px;margin:0 0 16px;padding:16px 18px}
legend{font-weight:600;padding:0 6px}.hint{color:var(--mute);font-size:14px;margin:0 0 10px}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}
label{display:block;font-size:14px;color:var(--mute)}
input,select{width:100%;margin-top:4px;padding:9px 10px;border:1px solid #b9c3b8;border-radius:4px;font:inherit;color:var(--ink);background:#fff}
input:focus,select:focus,button:focus-visible{outline:3px solid #8fc4a8;outline-offset:1px}
button{font:inherit;font-weight:600;border:0;border-radius:4px;padding:12px 18px;background:var(--accent);color:#fff;cursor:pointer}
button.alt{background:#fff;color:var(--accent);border:1px solid var(--accent)}
aside{position:sticky;top:12px;align-self:start}
#out{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:18px}
.status{display:inline-block;font-size:13px;font-weight:600;color:var(--warn);border:1px solid var(--warn);border-radius:3px;padding:2px 8px}
.big{font:600 40px/1.1 Georgia,serif;margin:12px 0 2px}.unit{color:var(--mute)}
dl{display:grid;grid-template-columns:1fr auto;gap:6px 12px;margin:14px 0}dt{color:var(--mute)}dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.warn{background:#fff6e5;border-left:3px solid var(--warn);padding:8px 10px;margin:8px 0;font-size:14px}
.err{background:#fdecea;border-left:3px solid #b3261e;padding:8px 10px;margin:8px 0;font-size:14px}
code{font-size:12px;word-break:break-all}
@media print{header p,form,.noprint{display:none}main{display:block}aside{position:static}}
</style></head><body>
<header><h1>Carbon estimate for your farm</h1>
<p>Enter your soil test results from before and after you changed your practices. The estimate is built only from what you enter, and it is not an issued carbon credit.</p></header>
<main><form id="f" autocomplete="off">
<fieldset><legend>Farm</legend>
<div class="row"><label>Registered farm<select id="farm"><option value="">Enter manually</option></select></label>
<label>Farm name<input id="name" required></label>
<label>Area (hectares)<input id="area" type="number" step="any" min="0" required></label></div>
<p class="hint" id="ctx"></p></fieldset>

<fieldset><legend>Baseline soil test (before the change)</legend>
<p class="hint">Use a lab result. Fill the spread fields if the lab averaged several samples.</p>
<div class="row" data-t="b">
<label>Sampling date<input name="date" type="date" required></label>
<label>Organic carbon (%)<input name="soc_percent" type="number" step="any" required></label>
<label>Bulk density (g/cm³)<input name="bulk_density" type="number" step="any" required></label>
<label>Depth sampled (cm)<input name="depth_cm" type="number" step="any" value="30" required></label>
<label>Stones/gravel (%)<input name="coarse_fragments_pct" type="number" step="any" value="0"></label>
<label>Number of samples<input name="n_samples" type="number" min="0" value="0"></label>
<label>Spread of organic carbon (SD, %)<input name="soc_sd_percent" type="number" step="any"></label></div></fieldset>

<fieldset><legend>Current soil test (latest)</legend>
<div class="row" data-t="c">
<label>Sampling date<input name="date" type="date" required></label>
<label>Organic carbon (%)<input name="soc_percent" type="number" step="any" required></label>
<label>Bulk density (g/cm³)<input name="bulk_density" type="number" step="any" required></label>
<label>Depth sampled (cm)<input name="depth_cm" type="number" step="any" value="30" required></label>
<label>Stones/gravel (%)<input name="coarse_fragments_pct" type="number" step="any" value="0"></label>
<label>Number of samples<input name="n_samples" type="number" min="0" value="0"></label>
<label>Spread of organic carbon (SD, %)<input name="soc_sd_percent" type="number" step="any"></label></div></fieldset>

<fieldset><legend>Farm practices (recorded as evidence)</legend>
<div class="row" data-t="m">
<label>Crop<input name="crop"></label><label>Irrigation<input name="irrigation"></label>
<label>Fertilizer (tons)<input name="fertilizer_tons" type="number" step="any"></label>
<label>Pesticide (kg)<input name="pesticide_kg" type="number" step="any"></label>
<label>Yield (tons)<input name="yield_tons" type="number" step="any"></label>
<label>Soil type<input name="soil_type"></label><label>Season<input name="season"></label>
<label>Practice changed<input name="practice_change" placeholder="e.g. cover crop, no-till"></label></div></fieldset>
<button type="submit">Calculate estimate</button></form>

<aside><div id="out"><p class="hint">Your estimate appears here after you calculate.</p></div></aside></main>
<script>
const $=s=>document.querySelector(s);
const grab=sel=>{const o={};document.querySelectorAll(sel+' input').forEach(i=>{
 if(i.value!=='')o[i.name]=i.type==='number'?parseFloat(i.value):i.value});return o};
fetch('/api/farms').then(r=>r.json()).then(d=>{
 d.farms.forEach(f=>{const o=document.createElement('option');o.value=f.id;o.textContent=f.name;
  o.dataset.area=f.area_ha||'';o.dataset.name=f.name;$('#farm').appendChild(o)});
 if(!d.module0)$('#ctx').textContent='Module 0 not reachable, so enter farm name and area manually.'});
$('#farm').onchange=async e=>{const id=e.target.value;if(!id)return;
 const o=e.target.selectedOptions[0];$('#name').value=o.dataset.name;if(o.dataset.area)$('#area').value=o.dataset.area;
 const c=await (await fetch('/api/farm-context/'+id)).json();
 if(c.area_ha&&!$('#area').value)$('#area').value=c.area_ha;
 $('#ctx').textContent=c.mean_ndvi!=null?('Latest satellite mean NDVI for this farm: '+c.mean_ndvi.toFixed(2)+' (vegetation evidence only).')
  :'No satellite NDVI observation found for this farm yet.'};
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function show(r){const x=r.result,u=x.uncertainty;let h='<span class="status">'+esc(x.status)+'</span>';
 h+='<div class="big">'+x.co2e_tCO2e+' <span class="unit">tCO₂e</span></div>';
 h+=u?'<div>90% range: '+u.co2e_interval_90pct[0]+' to '+u.co2e_interval_90pct[1]+' tCO₂e<br>Conservative value: <b>'+x.conservative_co2e_tCO2e+' tCO₂e</b></div>'
  :'<div class="warn">'+esc(x.uncertainty_note)+'</div>';
 h+='<dl><dt>Baseline SOC</dt><dd>'+x.baseline_soc_stock_tC_ha+' tC/ha</dd><dt>Current SOC</dt><dd>'+x.current_soc_stock_tC_ha+' tC/ha</dd>'
  +'<dt>Change</dt><dd>'+x.soc_change_tC_ha+' tC/ha</dd><dt>Change per year</dt><dd>'+(x.soc_change_tC_ha_per_year??'n/a')+' tC/ha</dd>'
  +'<dt>Area</dt><dd>'+x.area_ha+' ha</dd><dt>Satellite NDVI</dt><dd>'+(r.satellite_context.mean_ndvi!=null?r.satellite_context.mean_ndvi.toFixed(2):'not available')+'</dd></dl>';
 (x.warnings||[]).forEach(w=>h+='<div class="warn">'+esc(w)+'</div>');
 if(u)h+='<p class="hint">'+esc(u.method)+'</p>';
 h+='<p class="hint">Source: farmer-reported soil tests. Estimate only; not verified and not an issued carbon credit.</p>';
 h+='<p class="hint">Evidence fingerprint (SHA-256):<br><code>'+r.evidence_sha256+'</code></p>';
 h+='<div class="noprint"><button class="alt" onclick="window.print()">Print or save as PDF</button> '
  +'<button class="alt" onclick="dl()">Download JSON</button></div>';$('#out').innerHTML=h;window._rec=r}
function dl(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(window._rec,null,2)],{type:'application/json'}));
 a.download='carbon_estimate_'+window._rec.id+'.json';a.click()}
$('#f').onsubmit=async e=>{e.preventDefault();
 const body={farm_id:$('#farm').value||null,farm_name:$('#name').value,area_ha:parseFloat($('#area').value),
  baseline:grab('[data-t=b]'),current:grab('[data-t=c]'),management:grab('[data-t=m]')};
 const res=await fetch('/api/estimate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const d=await res.json();
 if(!res.ok){$('#out').innerHTML='<span class="status">INSUFFICIENT DATA</span>'+(d.errors||[d.detail||'Check the form.']).map(x=>'<div class="err">'+esc(typeof x==='string'?x:JSON.stringify(x))+'</div>').join('');return}
 show(d)};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
