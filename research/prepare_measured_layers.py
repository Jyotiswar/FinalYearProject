"""Convert documented measured fine-earth layers to fixed-depth stock candidates.

Input is a reviewed, normalized table, not raw WoSIS/LUCAS files.
No imputation, depth extrapolation, guessed dates, or mixing mass/volume fragments.
"""
import argparse, hashlib, json, math, re
from datetime import date
from pathlib import Path
import pandas as pd

REQUIRED=['profile_id','layer_id','latitude','longitude','coordinate_uncertainty_m','sample_date',
          'depth_top_cm','depth_bottom_cm','organic_carbon_pct','bulk_density_g_cm3',
          'coarse_fragment_volume_pct','bulk_density_basis','source_kind','source_reference','depth_reference']

def profile_stock(g,depth):
    for c in ['latitude','longitude','coordinate_uncertainty_m','sample_date','source_kind','depth_reference']:
        if g[c].nunique(dropna=False)!=1: raise ValueError('Inconsistent profile '+c)
    r=g.iloc[0]
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',str(r.sample_date)): raise ValueError('Exact sample date required')
    day=date.fromisoformat(str(r.sample_date))
    if day<date(2017,4,1): raise ValueError('Predates eligible Sentinel-2 period')
    if not -80<=float(r.latitude)<=84 or not -180<=float(r.longitude)<=180 or not 0<=float(r.coordinate_uncertainty_m)<=30:
        raise ValueError('Coordinates/uncertainty unsuitable')
    if r.source_kind not in ('MEASURED_LAB','WOSIS_MEASURED') or r.depth_reference!='MINERAL_SOIL_SURFACE':
        raise ValueError('Measured mineral-soil layer evidence required')
    if g.layer_id.isna().any() or g.layer_id.duplicated().any(): raise ValueError('Duplicate/missing layer ID')
    g=g.copy()
    nums=['depth_top_cm','depth_bottom_cm','organic_carbon_pct','bulk_density_g_cm3','coarse_fragment_volume_pct']
    for c in nums: g[c]=pd.to_numeric(g[c],errors='raise')
    g=g.sort_values('depth_top_cm')
    selected=g[g.depth_top_cm<depth]
    cursor=0.; total=0.; sources=[]
    for l in selected.itertuples():
        top,bot,oc,bd,cf=[float(getattr(l,k)) for k in nums]
        if not all(math.isfinite(x) for x in (top,bot,oc,bd,cf)): raise ValueError('Missing numeric layer field')
        if abs(top-cursor)>1e-6 or not top<bot<=depth: raise ValueError('Layer gap, overlap or layer crosses target depth')
        if not 0<=oc<=100 or not 0<bd<=3 or not 0<=cf<100 or l.bulk_density_basis!='FINE_EARTH_DRY_MASS_PER_FINE_EARTH_VOLUME':
            raise ValueError('Unsupported carbon, bulk density or coarse-volume basis')
        if pd.isna(l.source_reference) or not str(l.source_reference).strip() or re.search('synthetic|simulated|demo',str(l.source_reference),re.I):
            raise ValueError('Invalid measurement provenance')
        total+=oc*bd*(bot-top)*(1-cf/100); cursor=bot; sources.append(str(l.source_reference))
    if abs(cursor-depth)>1e-6: raise ValueError('Incomplete exact depth; no extrapolation')
    return dict(profile_id=str(r.profile_id),latitude=float(r.latitude),longitude=float(r.longitude),coordinate_uncertainty_m=float(r.coordinate_uncertainty_m),
                sample_date=str(r.sample_date),depth_top_cm=0,depth_bottom_cm=depth,depth_reference=r.depth_reference,
                soc_tC_ha=total,target_type='SOC_STOCK_TC_HA' if depth==30 else 'SOC_STOCK_0_20_TC_HA',
                support_type='POINT',stock_quality='DOCUMENTED_FRAGMENT_VOLUME',source_kind=r.source_kind,
                source_reference='; '.join(sorted(set(sources))),layer_count=len(selected))

def run(src,out,depth):
    src,out=Path(src),Path(out); d=pd.read_csv(src,dtype={'profile_id':str,'layer_id':str,'sample_date':str})
    if not set(REQUIRED).issubset(d): raise ValueError('Missing fields: '+str(sorted(set(REQUIRED)-set(d))))
    if d.profile_id.isna().any(): raise ValueError('Missing profile IDs')
    good=[]; rejected=[]
    for pid,g in d.groupby('profile_id',sort=False):
        try: good.append(profile_stock(g,depth))
        except (ValueError,TypeError) as e: rejected.append(dict(profile_id=pid,reason=str(e)))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(good,columns=list(good[0]) if good else ['profile_id','soc_tC_ha','depth_bottom_cm']).to_csv(out/f'candidates_0_{depth}cm.csv',index=False)
    pd.DataFrame(rejected,columns=['profile_id','reason']).to_csv(out/'rejected.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),depth_cm=depth,
               eligible=len(good),rejected=len(rejected),note='Input provenance supplied, not independently verified; no layer imputation.'),indent=2),encoding='utf8')
    print('Eligible',len(good),'Rejected',len(rejected),'Depth',depth)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv');p.add_argument('--depth',type=int,choices=[20,30],required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.csv,a.out,a.depth)
