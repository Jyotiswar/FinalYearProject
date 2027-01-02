"""Bounded, resumable month-by-month registered-farm Sentinel-2 monitoring; independent of SOC."""
import argparse, hashlib, json, os, re, sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'research'/'results'/'farm_history'

def months(start,end):
    if start.day!=1 or end.day!=1 or not start<end: raise ValueError('Use month-start dates, end exclusive')
    while start<end:
        nxt=date(start.year+(start.month==12),start.month%12+1,1)
        yield start,nxt
        start=nxt

def aggregate(rows):
    import statistics
    result=[]
    for year in sorted({r['month'][:4] for r in rows}):
        group=[r for r in rows if r['month'].startswith(year)]
        ok=[r for r in group if r['status']=='MATCHED']
        result.append(dict(year=int(year),months_requested=len(group),months_matched=len(ok),
                           median_monthly_ndvi=statistics.median([r['ndvi_mean'] for r in ok]) if ok else None,
                           median_monthly_vegetation_fraction=statistics.median([r['vegetation_fraction'] for r in ok]) if ok else None,
                           complete_calendar_year=len(group)==len(ok)==12))
    return result

def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8'); tmp.replace(path)

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def run(fid,start,end,root,confirm,api,attempts):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',fid): raise ValueError('Invalid farm ID')
    windows=list(months(start,end))
    if len(windows)>120 or not 1<=attempts<=5 or start<date(2017,4,1) or end>date.today().replace(day=1):
        raise ValueError('Use 1–120 completed months since April 2017; 1–5 retries per month')
    print(f'{fid}: {len(windows)} monthly catalog windows; up to {len(windows)*attempts} Process requests (excluding API retries)')
    if not confirm: return
    import requests
    from shapely.geometry import shape
    sys.path.insert(0,str(ROOT/'research'/'copernicus'))
    from copernicus_client import Client,eligible,utc
    from satellite_features import local
    res=requests.get(api.rstrip('/')+'/api/farms/'+fid,timeout=30); res.raise_for_status(); farm=res.json()
    if farm['properties'].get('synthetic') or fid.startswith('SYNTH_'): raise ValueError('Synthetic farm excluded')
    geom=shape(farm['geometry'])
    if geom.geom_type not in ('Polygon','MultiPolygon') or geom.is_empty or not geom.is_valid: raise ValueError('Invalid polygon')
    out=Path(root)/fid
    max_cloud=float(os.environ.get('S2_MAX_CLOUD_COVER','25'))
    if not 0<=max_cloud<=100: raise ValueError('Invalid cloud threshold')
    config=dict(farm_id=fid,geometry_sha256=hashlib.sha256(json.dumps(farm['geometry'],sort_keys=True).encode()).hexdigest(),
                start=str(start),end_exclusive=str(end),attempts=attempts,max_cloud=max_cloud,clear_fraction_min=.7,
                feature_version='CDSE_LAND_10M_V1',selection='Newest eligible clear Sentinel-2 observation per calendar month')
    cp=out/'configuration.json'
    if cp.exists() and json.loads(cp.read_text())!=config: raise ValueError('Different history configuration; use a different --out')
    save(cp,config); client=Client(); rows=[]
    for a,b in windows:
        key=a.strftime('%Y-%m'); p=out/'evidence'/key/'result.json'; raster=p.parent/'scene.tif'
        if p.exists():
            row=json.loads(p.read_text())
            if row['status']=='MATCHED' and (not raster.exists() or sha(raster)!=row['raster_sha256']):
                raise ValueError('Cached raster hash mismatch: '+key)
        else:
            first=datetime.combine(a,datetime.min.time(),tzinfo=timezone.utc)
            last=datetime.combine(b,datetime.min.time(),tzinfo=timezone.utc)-timedelta(milliseconds=1)
            scenes=list(eligible(client.catalog(geom,first,last),max_cloud))
            row=dict(month=key,status='NO_USABLE_SCENE',eligible_candidates=len(scenes),rejected=[])
            for scene in scenes[:attempts]:
                try:
                    evidence=client.retrieve(geom,scene,raster,max_cloud=max_cloud)
                    features,clear=local(raster,geom)
                    row.update(status='MATCHED',scene_id=scene['id'],scene_datetime=scene['properties']['datetime'],
                               clear_fraction=clear,**features,**evidence); break
                except ValueError as e:
                    raster.unlink(missing_ok=True); row['rejected'].append(dict(scene_id=scene['id'],reason=str(e)))
            save(p,row)
        rows.append(row)
        save(out/'history.json',dict(configuration=config,monthly=rows,annual=aggregate(rows),
              disclaimer='Vegetation monitoring only. Missing months are not imputed; one snapshot/month, not monthly mean. No SOC or sequestration inference.'))
        print(key,row['status'],flush=True)
    print('Saved',out/'history.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--farm-id',required=True); p.add_argument('--start',required=True,type=date.fromisoformat)
    p.add_argument('--end',required=True,type=date.fromisoformat); p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--api',default='http://127.0.0.1:8000'); p.add_argument('--attempts',type=int,default=3)
    p.add_argument('--run',action='store_true'); a=p.parse_args()
    run(a.farm_id,a.start,a.end,a.out,a.run,a.api,a.attempts)
