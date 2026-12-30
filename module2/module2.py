import argparse, csv, json, math, os, threading
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'farmer_soc_data.csv'
API = os.getenv('GREENLEDGER_FARM_API', 'http://127.0.0.1:8000').rstrip('/')
LOCK = threading.Lock()
with DATA.open(newline='', encoding='utf-8') as f:
    HEADERS = next(csv.reader(f))
app = FastAPI(title='GreenLedger SOC')
app.add_middleware(CORSMiddleware, allow_origins=['http://127.0.0.1:8000','http://localhost:8000'], allow_methods=['GET'], allow_headers=['*'])
DEMO_FILE = ROOT / 'data' / 'GreenLedger_Synthetic_Farmer_SOC.csv'
with DEMO_FILE.open(newline='', encoding='utf-8') as f:
    DEMOS = {r['farm_id']: r for r in csv.DictReader(f) if r['soil_data_source']=='SYNTHETIC'}
def demo_properties(r):
    return {'farm_id':r['farm_id'], 'farm_name':'DEMO '+r['farm_id']+' | '+r['crop_type'], 'area_ha':float(r['farm_area_ha']), 'synthetic':True}
@app.get('/api/demo-farms')
def demo_farms():
    return {'farms':[{'properties':demo_properties(r)} for r in DEMOS.values()]}

class Soil(BaseModel):
    soil_type: str = 'Unknown'
    crop_type: str = ''
    organic_carbon_pct: float | None = Field(None, ge=0, le=100)
    bulk_density_g_cm3: float | None = Field(None, gt=0, le=3)
    depth_top_cm: float = Field(0, ge=0, lt=30)
    depth_bottom_cm: float = Field(30, gt=0, le=30)
    coarse_fragments_vol_pct: float | None = Field(None, ge=0, le=100)
    soil_ph: float | None = Field(None, ge=0, le=14)
    nitrogen_kg_ha: float | None = Field(None, ge=0)
    phosphorus_kg_ha: float | None = Field(None, ge=0)
    potassium_kg_ha: float | None = Field(None, ge=0)
    irrigation_type: str = 'Unknown'
    fertilizer_kg_ha_year: float | None = Field(None, ge=0)
    manure_kg_ha_year: float | None = Field(None, ge=0)
    tillage_practice: str = 'Unknown'
    residue_management: str = 'Unknown'
    previous_crop: str = ''
    soil_test_date: date
    soil_data_source: str = 'Unknown'
    sample_reference: str = ''

def fetch(path):
    try:
        with urlopen(API + path, timeout=10) as r: return json.load(r)
    except Exception as e: raise HTTPException(502, f'Module 0 lookup failed: {e}')

def farm(fid):
    f = fetch('/api/farms/' + quote(fid, safe=''))
    p = f['properties']
    if p['farm_id'] != fid or not math.isfinite(float(p['area_ha'])) or float(p['area_ha']) <= 0: raise HTTPException(422, 'Invalid farm area or ID')
    return p

def stock(row):
    keys = ['organic_carbon_pct','bulk_density_g_cm3','depth_top_cm','depth_bottom_cm','coarse_fragments_vol_pct']
    if any(row.get(k) in (None,'') for k in keys): return None
    oc,bd,top,bottom,cf = (float(row[k]) for k in keys)
    return oc*bd*(bottom-top)*(1-cf/100)

def records(fid):
    with LOCK, DATA.open(newline='',encoding='utf-8') as f: return [r for r in csv.DictReader(f) if r['farm_id']==fid]

def summarize(rows, area):
    # One representative profile per date; latest submission replaces a matching layer.
    groups = {}
    for r in rows:
        groups.setdefault(r['soil_test_date'], {})[(float(r['depth_top_cm']),float(r['depth_bottom_cm']))] = r
    profiles=[]
    for day,layers in sorted(groups.items()):
        end=0; total=0; valid=True
        for (top,bottom),r in sorted(layers.items()):
            s=stock(r)
            if top!=end or bottom<=top or s is None: valid=False; break
            total+=s; end=bottom
        if valid and end==30:
            profiles.append({'date':day,'soc_tC_ha':round(total,6),'farm_stock_tC':round(total*area,6)})
    result={'status':'ESTIMATED_UNVERIFIED' if profiles else 'INSUFFICIENT_DATA','profiles':profiles,'gross_stock_change_tCO2e':None,'official_credits':None}
    if len(profiles)>=2:
        result['gross_stock_change_tCO2e']=round((profiles[-1]['soc_tC_ha']-profiles[0]['soc_tC_ha'])*area*44/12,4)
    return result

@app.get('/api/farms')
def farms():
    try:
        real=fetch('/api/farms')['farms']; warning=None
    except HTTPException:
        real=[]; warning='Module 0 unavailable; showing demo farms only.'
    combined=real+demo_farms()['farms']
    return {'farms':combined,'count':len(combined),'warning':warning}
@app.get('/api/farms/{fid}/soil-data')
def get(fid:str):
    if fid in DEMOS:
        r=DEMOS[fid]; p=demo_properties(r); result=summarize([r],p['area_ha']); result['status']='SYNTHETIC_DEMO_ONLY'; return {'farm':p,'records':[r],**result}
    p=farm(fid); rows=records(fid)
    return {'farm':p,'records':rows,**summarize(rows,float(p['area_ha']))}
@app.post('/api/farms/{fid}/soil-data')
def save(fid:str, soil:Soil):
    if fid in DEMOS: raise HTTPException(403,'Demo records are read-only')
    p=farm(fid)
    if soil.depth_bottom_cm<=soil.depth_top_cm or soil.soil_test_date>date.today(): raise HTTPException(422,'Invalid depth or future test date')
    if soil.soil_data_source not in ['Laboratory report','Soil Health Card','Farmer estimate','Unknown','SYNTHETIC']: raise HTTPException(422,'Invalid source')
    row=soil.model_dump(mode='json'); row.update(farm_id=fid,farm_area_ha=p['area_ha'],recorded_at=datetime.now(timezone.utc).isoformat())
    with LOCK, DATA.open('a',newline='',encoding='utf-8') as f: csv.DictWriter(f,fieldnames=HEADERS).writerow(row)
    return get(fid)
@app.get('/',response_class=HTMLResponse)
def home(): return (ROOT/'index.html').read_text(encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--farm-id'); parser.add_argument('--demo',action='store_true'); args=parser.parse_args()
    if args.demo:
        with (ROOT/'data'/'GreenLedger_Synthetic_Farmer_SOC.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        values=[stock(r) for r in rows]; print(json.dumps({'source':'SYNTHETIC','records':len(values),'mean_soc_tC_ha':sum(values)/len(values)},indent=2))
    elif args.farm_id: print(json.dumps(get(args.farm_id),indent=2))
    else:
        import uvicorn
        uvicorn.run(app,host='127.0.0.1',port=8002)
