"""Run the existing resumable matcher, then validate and export research-ready fusion records."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from match_satellite import BASE,CANDIDATES,prepare,run,atomic_csv,atomic_json
from satellite_features import FEATURES

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def finalize(profiles,out,scope):
    out=Path(out); expected=prepare(profiles,scope)
    conf=json.loads((out/'configuration.json').read_text())
    if conf['input_sha256']!=digest(profiles) or conf['scope']!=scope:
        raise ValueError('Input differs from acquisition configuration')
    d=pd.read_csv(out/'matched.csv',dtype={'profile_id':str})
    target='soc_tC_ha' if scope=='stock' else 'organic_carbon_pct'
    required=set(FEATURES+[target,'profile_id','sample_date','scene_date','scene_id','clear_fraction','satellite_source'])
    if required-set(d): raise ValueError(f'Missing columns: {required-set(d)}')
    if d.empty: raise ValueError('No successful satellite matches')
    if d.profile_id.duplicated().any() or not d.profile_id.isin(expected.profile_id).all(): raise ValueError('Unexpected or duplicate profile IDs')
    ref=expected.set_index('profile_id').loc[d.profile_id].reset_index()
    for col in [target,'latitude','longitude','coordinate_uncertainty_m']:
        if not np.allclose(pd.to_numeric(d[col]),pd.to_numeric(ref[col]),rtol=1e-10,atol=1e-10): raise ValueError(f'Soil mismatch: {col}')
    for col in ['sample_date','source_kind','source_reference','support_type','target_type']:
        if not d[col].astype(str).eq(ref[col].astype(str)).all(): raise ValueError(f'Provenance mismatch: {col}')
    delta=(pd.to_datetime(d.sample_date)-pd.to_datetime(d.scene_date)).dt.days
    if not delta.between(0,60).all() or not d.clear_fraction.between(.7,1).all(): raise ValueError('Invalid temporal or cloud match')
    if d.scene_id.isna().any() or not np.isfinite(d[FEATURES].astype(float)).all().all(): raise ValueError('Missing scene or feature')
    d['days_before_sample']=delta
    d['spatial_group']=d.siteID.astype(str) if 'siteID' in d else (np.floor(d.latitude*2).astype(str)+'_'+np.floor(d.longitude*2).astype(str))
    # Save full evidence and a distinct predictor/target view. Do not include laboratory
    # measurement fields, source IDs, or target-derived neighbors in predictors.
    atomic_csv(d,out/'fusion.csv')
    ids=['profile_id','spatial_group','latitude','longitude','sample_date','scene_id','scene_date']
    atomic_csv(d[ids+FEATURES+[target]],out/'model_input.csv')
    meta={'scope':scope,'target':target,'target_unit':'tC/ha' if scope=='stock' else 'percent',
          'rows':len(d),'spatial_groups':int(d.spatial_group.nunique()),'predictors':FEATURES,
          'source_sha256':digest(profiles),'matched_sha256':digest(out/'matched.csv'),
          'fusion_sha256':digest(out/'fusion.csv'),'model_input_sha256':digest(out/'model_input.csv'),
          'source_types':d.satellite_source.value_counts().to_dict(),
          'live_only':bool(d.satellite_source.eq('Earth Search Sentinel-2 L2A').all()),
          'note':'Point support; not farm-level validation. Compute spatial neighbors within training folds only.'}
    atomic_json(meta,out/'fusion_manifest.json')
    print(json.dumps(meta,indent=2))
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope',choices=['agricultural','all','stock'],default='agricultural')
    p.add_argument('--profiles',type=Path); p.add_argument('--out',type=Path)
    p.add_argument('--limit',type=int); p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--dry-run',action='store_true'); p.add_argument('--finalize-only',action='store_true')
    p.add_argument('--local-manifest',type=Path)
    a=p.parse_args()
    if a.scope=='stock' and not a.profiles: p.error('stock requires --profiles')
    if a.scope!='stock' and a.profiles: p.error('--profiles is reserved for stock')
    if a.limit is not None and a.limit<1: p.error('--limit must be positive')
    path=a.profiles or CANDIDATES[a.scope]; out=a.out or BASE/'outputs'/a.scope
    if not a.finalize_only: run(path,out,a.scope,a.limit,a.retry_failed,a.dry_run,a.local_manifest)
    if not a.dry_run: finalize(path,out,a.scope)
