"""Re-run real SAM/SILVIA on an existing registered-farm image without modifying the farm database."""
import argparse, json, os, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def run(fid,sid,api,out):
    import requests
    from shapely.geometry import shape
    if not re.fullmatch(r'[A-Za-z0-9_-]+',fid): raise ValueError('Invalid farm ID')
    def get(path):
        r=requests.get(api.rstrip('/')+path,timeout=30);r.raise_for_status();return r.json()
    farm=get('/api/farms/'+fid)
    obs=[o for o in get('/api/farms/'+fid+'/observations')['observations'] if o.get('scene_id')==sid and o.get('satellite_collection')=='sentinel-2-l2a']
    if len(obs)!=1: raise ValueError('Scene must be present uniquely in registered farm Sentinel-2 history')
    o=obs[0]; image=Path(o['image_path'])
    if not image.is_absolute(): image=ROOT/'module1'/image
    if not image.is_file(): raise ValueError('Local registered satellite image missing')
    geom=shape(farm['geometry']); props=farm['properties']
    if geom.is_empty or not geom.is_valid or props.get('synthetic') or fid.startswith('SYNTH_'): raise ValueError('Invalid or synthetic farm')
    out=Path(out).resolve(); os.chdir(ROOT/'module1'); sys.path.insert(0,str(ROOT/'module1'))
    import module1 as mod
    if mod.mask_generator.generator is None: raise RuntimeError('Real SAM checkpoint required; fallback excluded')
    f={**props,'geometry_wgs84':geom,'geometry_geojson':farm['geometry']}
    scene={'id':sid,'properties':{'datetime':o['observation_date'],'eo:cloud_cover':o.get('cloud_cover_pct')}}
    result=mod.process_observation(f,scene,image,evidence_only=True,evidence_dir=out)
    print(json.dumps({'scene_id':sid,'group_id':fid,'prediction_tif':result['segmentation_path']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--farm-id',required=True);p.add_argument('--scene-id',required=True)
    p.add_argument('--api',default='http://127.0.0.1:8000');p.add_argument('--out',required=True)
    a=p.parse_args();run(a.farm_id,a.scene_id,a.api,a.out)
