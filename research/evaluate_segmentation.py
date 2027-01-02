"""Evaluate independently labelled vegetation masks against saved NDVI/SAM/SILVIA predictions."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

METHODS = ('NDVI >= 0.1','SAM RGB union (class-agnostic)','SAM + SILVIA')

def counts(pred, truth, valid):
    p,t = np.asarray(pred,dtype=bool), np.asarray(truth,dtype=bool)
    v = np.asarray(valid,dtype=bool)
    if p.shape!=t.shape or t.shape!=v.shape or not v.any(): raise ValueError('Invalid or empty evaluation grid')
    return dict(tp=int((p&t&v).sum()),fp=int((p&~t&v).sum()),fn=int((~p&t&v).sum()),tn=int((~p&~t&v).sum()))

def metrics(c):
    a,b,d = c['tp'],c['fp'],c['fn']
    def div(x,y): return x/y if y else None
    return dict(IoU=div(a,a+b+d),Dice=div(2*a,2*a+b+d),Precision=div(a,a+b),Recall=div(a,a+d))

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def evaluate(manifest,out):
    import pandas as pd
    import rasterio
    manifest,out=Path(manifest),Path(out)
    records=pd.read_csv(manifest,dtype=str,keep_default_na=False)
    required={'scene_id','group_id','prediction_tif','label_tif','label_source','split'}
    if not required.issubset(records.columns) or records.empty: raise ValueError('Manifest is empty or missing columns')
    if records.scene_id.duplicated().any() or (records[list(required)].apply(lambda c:c.str.strip()).eq('')).any().any(): raise ValueError('Missing/duplicate scene or evidence')
    if not records.split.isin(['test','development']).all(): raise ValueError('Use test/development split only')
    if records.groupby('group_id').split.nunique().gt(1).any(): raise ValueError('Group leakage across splits')
    data=records[records.split=='test']; rows=[]; evidence=[]; configs=set(); label_hashes=set(); pred_hashes=set()
    if data.empty: raise ValueError('No held-out test scenes')
    for r in data.itertuples():
        if any(x in r.label_source.lower() for x in ('ndvi threshold','sam output','silvia output','synthetic','demo')):
            raise ValueError('Reference labels must be independent of the methods being tested')
        pred,lab=manifest.parent/r.prediction_tif,manifest.parent/r.label_tif
        ph,lh=digest(pred),digest(lab)
        if ph in pred_hashes or lh in label_hashes: raise ValueError('Duplicate raster evidence')
        pred_hashes.add(ph); label_hashes.add(lh)
        with rasterio.open(pred) as p, rasterio.open(lab) as l:
            if p.count!=4 or l.count!=1 or p.crs is None or p.crs!=l.crs or p.transform!=l.transform or p.shape!=l.shape:
                raise ValueError('Predictions and independent labels must use exactly the same georeferenced grid')
            if p.tags().get('segmentation_backend')!='SAM' or p.tags().get('scene_id')!=r.scene_id:
                raise ValueError('Missing genuine SAM/scene tag; fallback segmentation excluded')
            tags=p.tags()
            if tags.get('spectral_input')!='RAW_REFLECTANCE_V2' or not tags.get('sam_checkpoint_sha256') or not tags.get('pipeline_code_sha256'):
                raise ValueError('Re-run corrected reflectance pipeline to obtain versioned prediction evidence')
            config=tuple(tags.get(k) for k in ('pipeline_code_sha256','sam_checkpoint_sha256','sam_model_type','fast_mode','voting_is','voting_im','spectral_threshold','spectral_min_coverage'))
            configs.add(config)
            if len(configs)>1: raise ValueError('Mixed model or SILVIA configurations in one experiment')
            if tuple(p.descriptions)!=('NDVI threshold','SAM RGB union','SAM+SILVIA','valid polygon pixels'):
                raise ValueError('Unexpected prediction band order')
            arr=p.read(); labels=l.read(1)
            if not np.isin(arr,[0,1]).all() or not np.isin(labels,[0,1,255]).all() or l.nodata not in (None,255):
                raise ValueError('Masks must use 0/1; reference 255 is ignore')
            valid=arr[3].astype(bool)&(labels!=255)&(l.read_masks(1)>0)
            for name,mask in zip(METHODS,arr[:3]):
                c=counts(mask,labels==1,valid)
                rows.append(dict(scene_id=r.scene_id,group_id=r.group_id,method=name,valid_pixels=int(valid.sum()),**c,**metrics(c)))
            evidence.append(dict(scene_id=r.scene_id,group_id=r.group_id,prediction_sha256=ph,label_sha256=lh,label_source=r.label_source,
                                 prediction_tags=p.tags(),valid_pixels=int(valid.sum()),positive_reference_pixels=int((valid&(labels==1)).sum())))
    d=pd.DataFrame(rows); overview=[]; groups=[]
    for name,g in d.groupby('method',sort=False):
        c={k:int(g[k].sum()) for k in ('tp','fp','fn','tn')}; overview.append(dict(method=name,**c,**metrics(c)))
        for gid,h in g.groupby('group_id'):
            groups.append(dict(method=name,group_id=gid,**metrics({k:int(h[k].sum()) for k in c})))
    gs=pd.DataFrame(groups); ov=pd.DataFrame(overview)
    for m in ('IoU','Dice','Precision','Recall'):
        ov['group_macro_'+m]=ov.method.map(gs.groupby('method')[m].mean())
    if data.group_id.nunique()<2: status='PILOT_SINGLE_GROUP'
    else: status='HELD_OUT_LABEL_EVALUATION'
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'per_scene.csv',index=False); gs.to_csv(out/'per_group.csv',index=False); ov.to_csv(out/'comparison.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(status=status,scene_count=len(data),group_count=data.group_id.nunique(),
         input_sha256=digest(manifest),code_sha256=digest(__file__),evidence=evidence,
         notes=['Labels supplied by user; independence not independently verified. No tuning on test labels.',
                'Unfiltered SAM union is class-agnostic, not a dedicated vegetation classifier.',
                'Report group-macro and pixel-pooled metrics; pixels are spatially correlated. Undefined metrics remain blank.']),indent=2),encoding='utf8')
    print(ov.to_string(index=False)); return ov

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('manifest'); p.add_argument('--out',required=True)
    a=p.parse_args(); evaluate(a.manifest,a.out)
