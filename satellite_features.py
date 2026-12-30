"""Consistent Sentinel-2 feature extraction from local 5-band reflectance TIFFs or STAC COGs."""
import argparse, json, math
from pathlib import Path
from datetime import date, timedelta
import numpy as np
import pandas as pd
import requests, rasterio
from rasterio.features import geometry_mask
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from shapely.geometry import shape, mapping, Point
from shapely.ops import transform
from pyproj import Transformer, Geod

SPECTRAL=['ndvi_mean','ndvi_std','ndvi_median','vegetation_fraction','blue_mean','green_mean','red_mean','nir_mean','exg_mean','tgi_mean','vari_mean','gli_mean','ngrdi_mean']
GEO=['support_area_ha','support_perimeter_km','support_compactness']
FEATURES=SPECTRAL+GEO
SCL_VALID=(4,5)  # land vegetation and non-vegetated land only
API='https://earth-search.aws.element84.com/v1/search'

def support(row):
    if row.get('support_type')=='FIELD':
        g=shape(json.loads(row['geometry_json']) if isinstance(row['geometry_json'],str) else row['geometry_json'])
        if g.geom_type not in ('Polygon','MultiPolygon') or g.is_empty or not g.is_valid: raise ValueError('Invalid field polygon')
        return g
    lon,lat=float(row['longitude']),float(row['latitude']); crs=utm(lon,lat)
    f=Transformer.from_crs(4326,crs,always_xy=True).transform; b=Transformer.from_crs(crs,4326,always_xy=True).transform
    return transform(b,transform(f,Point(lon,lat)).buffer(30,quad_segs=8))

def utm(lon,lat):
    if not -80<=lat<=84: raise ValueError('UTM coverage only')
    return 32600+(min(60,max(1,int((lon+180)//6)+1))) if lat>=0 else 32700+min(60,max(1,int((lon+180)//6)+1))

def summarize(data, mask, geom):
    blue,green,red,nir,scl=data; valid=mask & np.isin(scl,SCL_VALID) & np.isfinite(data[:4]).all(axis=0) & ((nir+red)>1e-8)
    frac=valid.sum()/max(mask.sum(),1)
    if valid.sum()<5 or frac<.70: raise ValueError(f'Insufficient clear pixels ({frac:.1%})')
    ndvi=np.clip((nir[valid]-red[valid])/(nir[valid]+red[valid]),-1,1)
    from shapely.geometry.polygon import orient
    oriented=orient(geom,sign=1.) if geom.geom_type=='Polygon' else type(geom)([orient(g,sign=1.) for g in geom.geoms])
    area,perim=Geod(ellps='WGS84').geometry_area_perimeter(oriented); area=abs(area)
    if area<=0 or perim<=0: raise ValueError('Invalid support area')
    b,g,r,n=[band[valid] for band in (blue,green,red,nir)]
    def mean_ratio(num,den):
        ok=np.abs(den)>1e-6
        # An undefined index is not fabricated. Reject a scene with no defined values.
        if not ok.any(): raise ValueError('Undefined spectral index')
        return float(np.mean(num[ok]/den[ok]))
    values=[float(ndvi.mean()),float(ndvi.std()),float(np.median(ndvi)),float((ndvi>=.1).mean()),*[float(x.mean()) for x in (b,g,r,n)],float((2*g-r-b).mean()),float((g-.39*r-.61*b).mean()),mean_ratio(g-r,g+r-b),mean_ratio(2*g-r-b,2*g+r+b),mean_ratio(g-r,g+r),area/10000,perim/1000,4*math.pi*area/perim**2]
    return dict(zip(FEATURES,values)),float(frac)


def local(path,geom):
    with rasterio.open(path) as src:
        if src.count<5 or src.crs is None: raise ValueError('Expected georeferenced 5-band B02/B03/B04/B08/SCL reflectance TIFF')
        g=transform(Transformer.from_crs(4326,src.crs,always_xy=True).transform,geom)
        from shapely.geometry import box
        if not box(*src.bounds).covers(g): raise ValueError('Raster does not cover entire support')
        data=src.read([1,2,3,4,5],masked=True).astype('float32').filled(np.nan)
        if np.nanmax(data[:4])>2: raise ValueError('Expected reflectance not raw digital numbers')
        mask=geometry_mask([mapping(g)],out_shape=(src.height,src.width),transform=src.transform,invert=True)
        return summarize(data,mask,geom)

def remote(row,lookback=60):
    geom=support(row); end=date.fromisoformat(str(row['sample_date'])[:10]); start=end-timedelta(days=lookback)
    req={'collections':['sentinel-2-c1-l2a'],'intersects':mapping(geom),'datetime':f'{start}T00:00:00Z/{end}T23:59:59Z','limit':30}
    response=requests.post(API,json=req,timeout=(15,60)); response.raise_for_status(); items=response.json()['features']
    if not items: raise ValueError('No Collection-1 L2A scenes in the requested 60-day window')
    items.sort(key=lambda i:(float(i['properties'].get('eo:cloud_cover') or 0) if i['properties'].get('eo:cloud_cover') is not None else 100,-pd.Timestamp(i['properties']['datetime']).timestamp()))
    centroid=geom.centroid; crs=utm(centroid.x,centroid.y); g=transform(Transformer.from_crs(4326,crs,always_xy=True).transform,geom)
    xmin,ymin,xmax,ymax=g.bounds; xmin=math.floor(xmin/10)*10; ymax=math.ceil(ymax/10)*10; w=math.ceil((xmax-xmin)/10); h=math.ceil((ymax-ymin)/10)
    if not 0<w*h<=2_000_000: raise ValueError('Support too large or empty')
    affine=from_origin(xmin,ymax,10,10); mask=geometry_mask([mapping(g)],out_shape=(h,w),transform=affine,invert=True)
    errors=[]
    for item in items[:15]:
        try:
            bands=[]
            with rasterio.Env(AWS_NO_SIGN_REQUEST='YES',GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
                for key in ['blue','green','red','nir','scl']:
                    asset=item['assets'][key]; meta=asset.get('raster:bands',[{}])[0]
                    with rasterio.open(asset['href']) as src:
                        with WarpedVRT(src,crs=f'EPSG:{crs}',transform=affine,width=w,height=h,resampling=Resampling.nearest) as vrt:
                            arr=vrt.read(1,masked=True).astype('float32').filled(np.nan)
                            if key!='scl':
                                if 'scale' not in meta or 'offset' not in meta: raise ValueError('Missing reflectance scale/offset metadata')
                                scale=float(meta['scale']); offset=float(meta['offset'])
                                if not np.isfinite(scale) or scale<=0 or not np.isfinite(offset): raise ValueError('Invalid reflectance metadata')
                                arr=arr*scale+offset
                            bands.append(arr)
            feat,clear=summarize(np.array(bands),mask,geom)
            return {**feat,'scene_id':item['id'],'scene_date':item['properties']['datetime'][:10],'clear_fraction':clear,'satellite_source':'Earth Search Sentinel-2 L2A','satellite_collection':item['collection'],'scene_cloud_cover':item['properties'].get('eo:cloud_cover'),'asset_urls_json':json.dumps({k:item['assets'][k]['href'] for k in ['blue','green','red','nir','scl']},sort_keys=True),'asset_calibration_json':json.dumps({k:item['assets'][k].get('raster:bands',[]) for k in ['blue','green','red','nir']},sort_keys=True)}
        except Exception as exc: errors.append(f'{item["id"]}: {exc}')
    raise ValueError('No usable clear Sentinel-2 scene: '+'; '.join(errors[:3]))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('profiles'); p.add_argument('out'); p.add_argument('--limit',type=int); p.add_argument('--local-manifest',help='CSV with profile_id,image_path,scene_id,scene_date; reflectance TIFFs'); a=p.parse_args(); d=pd.read_csv(a.profiles); out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    # Balanced deterministic round-robin over 0.5-degree cells if a budget is set.
    if a.limit:
        d=d.sample(frac=1,random_state=42).copy(); d['_cell']=np.floor(d.latitude*2).astype(str)+'_'+np.floor(d.longitude*2).astype(str); d['_rank']=d.groupby('_cell').cumcount(); d=d.sort_values('_rank',kind='stable').head(a.limit).drop(columns=['_cell','_rank'])
    manifest=pd.read_csv(a.local_manifest).set_index('profile_id') if a.local_manifest else None; good=[]; bad=[]
    for _,row in d.iterrows():
        try:
            r=row.to_dict();
            if manifest is not None:
                m=manifest.loc[row.profile_id]; delta=(pd.Timestamp(row.sample_date)-pd.Timestamp(m.scene_date)).days
                if not 0<=delta<=60: raise ValueError('Scene must be <=60 days before sampling')
                feat,clear=local(m.image_path,support(r)); result={**feat,'scene_id':m.scene_id,'scene_date':m.scene_date,'clear_fraction':clear,'satellite_source':'Local Sentinel-2 L2A reflectance TIFF'}
            else: result=remote(r)
            good.append({**r,**result}); print(f'{row.profile_id}: matched',flush=True)
        except Exception as exc: bad.append({'profile_id':row.profile_id,'reason':str(exc)}); print(f'{row.profile_id}: {exc}',flush=True)
        if good: pd.DataFrame(good).to_csv(out,index=False)
        pd.DataFrame(bad,columns=['profile_id','reason']).to_csv(out.with_suffix('.rejected.csv'),index=False)
    if not good: raise SystemExit('No matched observations; no training data generated.')
