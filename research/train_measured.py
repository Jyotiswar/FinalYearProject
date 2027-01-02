"""Measured SOC: spatial outer folds, fold-local neighbor labels, separate calibration."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from feature_schema import FEATURES, SPECTRAL, GEO, TARGET
NEIGHBORS=['neighbor_count','nearest_distance_km','neighbor_soc_weighted_mean','neighbor_soc_mean','neighbor_soc_std','neighbor_soc_min','neighbor_soc_max']

ROOT=Path(__file__).resolve().parents[1]

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def neighbor(row,reference):
    r=reference[(reference.profile_id.astype(str)!=str(row['profile_id'])) & (reference.sample_date.astype(str)<str(row['sample_date']))]
    lat,lon=np.radians(float(row['latitude'])),np.radians(float(row['longitude'])); la,lo=np.radians(r.latitude.to_numpy()),np.radians(r.longitude.to_numpy()); a=np.sin((la-lat)/2)**2+np.cos(lat)*np.cos(la)*np.sin((lo-lon)/2)**2; d=6371.0088*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
    idx=np.argsort(d,kind='stable')[:10]; idx=idx[d[idx]<=50]; dist=d[idx]; y=r[TARGET].to_numpy()[idx]
    if not len(y): return dict(zip(NEIGHBORS,[0]+[np.nan]*6))
    w=1/np.maximum(dist,.1)**2
    return dict(zip(NEIGHBORS,[len(y),float(dist.min()),float(np.average(y,weights=w)),float(y.mean()),float(y.std()),float(y.min()),float(y.max())]))

def enrich(frame,reference):
    return pd.concat([frame.reset_index(drop=True),pd.DataFrame([neighbor(row,reference) for _,row in frame.iterrows()])],axis=1)

def model(name):
    if name.startswith('CatBoost'):
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=350,depth=5,learning_rate=.04,random_seed=42,verbose=False,thread_count=2,allow_writing_files=False)
    if name=='Ridge': return make_pipeline(SimpleImputer(strategy='constant',fill_value=-999),StandardScaler(),Ridge(alpha=10))
    if name=='Random Forest': return make_pipeline(SimpleImputer(strategy='constant',fill_value=-999),RandomForestRegressor(n_estimators=150,min_samples_leaf=3,random_state=42,n_jobs=2))
    if name=='XGBoost':
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=200,max_depth=3,learning_rate=.05,random_state=42,n_jobs=2)
    if name=='LightGBM':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=200,max_depth=3,learning_rate=.05,random_state=42,n_jobs=2,verbosity=-1)
    raise ValueError(name)

def fit_predict(name,cols,fit,test):
    if name=='Mean' or not any(fit[c].nunique(dropna=True)>1 for c in cols): return np.full(len(test),fit[TARGET].mean())
    return np.maximum(0,model(name).fit(fit[cols],fit[TARGET]).predict(test[cols]))

def validate_input(d,kind):
    required=set(FEATURES+[TARGET,'profile_id','latitude','longitude','sample_date','scene_id','scene_date','source_kind','source_reference','support_type','clear_fraction','satellite_source','target_type','depth_top_cm','depth_bottom_cm','coordinate_uncertainty_m'])
    if required-set(d): raise ValueError(f'Missing columns {sorted(required-set(d))}')
    d=d[d.support_type==kind].copy()
    if d.empty or d.profile_id.isna().any(): raise ValueError('No eligible records or missing profile ID')
    d['profile_id']=d.profile_id.astype(str)
    if not d.target_type.eq('SOC_STOCK_TC_HA').all(): raise ValueError('Stock labels required, not concentration or annual exploratory data')
    if not (pd.to_numeric(d.depth_top_cm,errors='raise').eq(0) & pd.to_numeric(d.depth_bottom_cm,errors='raise').eq(30)).all(): raise ValueError('Exact 0–30 cm measurement support required')
    if not pd.to_numeric(d.coordinate_uncertainty_m,errors='coerce').between(0,30).all(): raise ValueError('Documented coordinate uncertainty <=30 m required')
    if d.profile_id.duplicated().any(): raise ValueError('Duplicate profile IDs: provide one matched scene per independent profile')
    if not d.source_kind.isin(['MEASURED_LAB','WOSIS_MEASURED']).all(): raise ValueError('Synthetic or unverified labels not allowed')
    if d.source_reference.isna().any() or d.source_reference.astype(str).str.strip().eq('').any() or d.source_reference.astype(str).str.contains('synthetic|simulated|demo',case=False).any(): raise ValueError('Invalid measurement provenance')
    if d.scene_id.isna().any() or d.scene_id.astype(str).str.strip().eq('').any() or not d.satellite_source.isin(['Copernicus Sentinel-2 L2A','Local Sentinel-2 L2A reflectance TIFF']).all(): raise ValueError('Missing Sentinel-2 provenance')
    delta=(pd.to_datetime(d.sample_date,format='%Y-%m-%d')-pd.to_datetime(d.scene_date,format='%Y-%m-%d')).dt.days
    if not delta.between(1,60).all(): raise ValueError('Satellite time mismatch')
    for c in FEATURES+[TARGET,'latitude','longitude','clear_fraction']: d[c]=pd.to_numeric(d[c],errors='raise')
    if not np.isfinite(d[FEATURES+[TARGET,'latitude','longitude','clear_fraction']]).all().all() or not d.clear_fraction.between(.7,1).all() or (d[TARGET]<0).any(): raise ValueError('Invalid feature/stock values')
    if not (d.latitude.between(-80,84)&d.longitude.between(-180,180)).all(): raise ValueError('Unsupported coordinates')
    if 'stock_quality' in d and not d.stock_quality.eq('DOCUMENTED_FRAGMENT_VOLUME').all(): raise ValueError('Unverified coarse-fragment conversion is excluded')
    if d.duplicated(['latitude','longitude','sample_date']).any(): raise ValueError('Duplicate sampling location and date')
    if kind=='FIELD' and ('sampling_design' not in d or not (d.sampling_design=='REPRESENTATIVE_FIELD_COMPOSITE').all()): raise ValueError('Field representative composite required')
    d['sample_date']=pd.to_datetime(d.sample_date).dt.strftime('%Y-%m-%d'); return d.reset_index(drop=True)

def radius(fit,cal,cols):
    m=model('CatBoost full').fit(fit[cols],fit[TARGET]); err=np.abs(cal[TARGET].to_numpy()-np.maximum(0,m.predict(cal[cols]))); rank=math.ceil((len(err)+1)*.9)
    if rank>len(err): raise ValueError('At least nine independent calibration observations are required')
    return m,float(np.sort(err)[rank-1])

def train(csv,out,kind):
    d=validate_input(pd.read_csv(csv),kind); groups=d.siteID.astype(str) if 'siteID' in d and d.siteID.notna().all() else (np.floor(d.latitude*2).astype(int).astype(str)+'_'+np.floor(d.longitude*2).astype(int).astype(str)); out=Path(out)
    if out.exists() and any(out.iterdir()): raise ValueError('Choose a new empty output directory to avoid mixing model artifacts')
    if len(d)<60 or groups.nunique()<10: raise ValueError('Need >=60 matched measured profiles and >=10 half-degree spatial groups; more data strongly recommended')
    import importlib.util
    missing=[name for name in ['catboost','xgboost','lightgbm'] if importlib.util.find_spec(name) is None]
    if missing: raise RuntimeError('Install research/requirements-validation.txt; missing '+', '.join(missing))
    if d[TARGET].nunique()<2: raise ValueError('Stock target has no variation')
    out.mkdir(parents=True,exist_ok=True)
    cols=FEATURES+NEIGHBORS; configs={'Mean':FEATURES,'Ridge':cols,'Random Forest':cols,'XGBoost':cols,'LightGBM':cols,'CatBoost bands only':['blue_mean','green_mean','red_mean','nir_mean'],'CatBoost spectral only':SPECTRAL,'CatBoost polygon only':GEO,'CatBoost neighbors only':NEIGHBORS,'CatBoost spectral+polygon':FEATURES,'CatBoost spectral+neighbors':SPECTRAL+NEIGHBORS,'CatBoost full':cols}; rows=[]
    for fold,(tr,te) in enumerate(GroupKFold(5).split(d,groups=groups),1):
        f,t=d.iloc[tr],d.iloc[te]; ff,tt=enrich(f,f),enrich(t,f)
        for name,features in configs.items():
            pred=fit_predict(name,features,ff,tt)
            for i,y in enumerate(pred): rows.append({'fold':fold,'model':name,'fit_fallback_mean':name!='Mean' and not any(ff[c].nunique(dropna=True)>1 for c in features),'profile_id':tt.iloc[i].profile_id,'actual':float(tt.iloc[i][TARGET]),'predicted':float(y)})
        fi,ci=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=42+fold).split(f,groups=groups.iloc[tr])); a,b=f.iloc[fi],f.iloc[ci]; m,r=radius(enrich(a,a),enrich(b,a),cols); q=enrich(t,a); pred=np.maximum(0,m.predict(q[cols]))
        for i,y in enumerate(pred):
            rows.append({'fold':fold,'model':'Mean calibrated','profile_id':q.iloc[i].profile_id,'actual':float(q.iloc[i][TARGET]),'predicted':float(a[TARGET].mean())})
            rows.append({'fold':fold,'model':'CatBoost calibrated','profile_id':q.iloc[i].profile_id,'actual':float(q.iloc[i][TARGET]),'predicted':float(y),'lower':max(0,float(y-r)),'upper':float(y+r)})
        print('Completed spatial fold',fold,flush=True)
    preds=pd.DataFrame(rows); metrics=[]
    assignments=d[['profile_id','latitude','longitude','sample_date']].copy(); assignments['group']=groups.to_numpy(); assignments['fold']=assignments.profile_id.map(preds[preds.model=='Mean'].set_index('profile_id').fold); assignments.to_csv(out/'folds.csv',index=False)
    for name,g in preds.groupby('model',sort=False):
        metrics.append({'model':name,'MAE':float(mean_absolute_error(g.actual,g.predicted)),'RMSE':float(mean_squared_error(g.actual,g.predicted)**.5),'R2':float(r2_score(g.actual,g.predicted)),'fallback_mean_folds':int(g.loc[g.get('fit_fallback_mean',False)==True,'fold'].nunique()) if 'fit_fallback_mean' in g else 0,**({'coverage':float(((g.actual>=g.lower)&(g.actual<=g.upper)).mean()),'width':float((g.upper-g.lower).mean())} if name=='CatBoost calibrated' else {})})
    preds.to_csv(out/'predictions.csv',index=False); pd.DataFrame(metrics).to_csv(out/'comparison.csv',index=False)
    # Freeze calibration groups: final model and neighbor reference use only fitting subset.
    fi,ci=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=99).split(d,groups=groups)); f,c=d.iloc[fi],d.iloc[ci]; m,r=radius(enrich(f,f),enrich(c,f),cols); m.save_model(str(out/'model.cbm')); f[['profile_id','latitude','longitude','sample_date',TARGET,'source_reference']].to_csv(out/'reference.csv',index=False)
    perf=next(x for x in metrics if x['model']=='CatBoost calibrated'); base=next(x for x in metrics if x['model']=='Mean calibrated'); import platform, importlib.metadata as im
    metadata={'python':platform.python_version(),'packages':{p:im.version(p) for p in ['numpy','pandas','scikit-learn','catboost','xgboost','lightgbm']},'training_code_sha256':digest(__file__),'folds_sha256':digest(out/'folds.csv'),'random_seed':42,'available':True,'feature_version':'CDSE_LAND_10M_V1','source_status':'MEASUREMENT_PROVENANCE_SUPPLIED_NOT_INDEPENDENTLY_VERIFIED','support_type':kind,'rows':len(d),'groups':int(groups.nunique()),'target':'SOC_Stock_0_30cm_tC_ha','feature_columns':cols,'mae_tC_ha':perf['MAE'],'rmse_tC_ha':perf['RMSE'],'r2':perf['R2'],'coverage':perf['coverage'],'mean_interval_width_tC_ha':perf['width'],'calibration_radius_tC_ha':r,'nominal_coverage':.9,'interval_limitation':'Empirical residual quantile; spatially correlated calibration observations do not establish distribution-free 90% group coverage.','fit_rows':len(f),'calibration_rows':len(c),'validation':'5-fold spatial GroupKFold with separate group calibration; siteID when available, otherwise 0.5-degree cells; no held-out neighbor targets','outperforms_mean':perf['RMSE']<base['RMSE'] and perf['R2']>0,'input_sha256':digest(csv),'model_sha256':digest(out/'model.cbm'),'reference_sha256':digest(out/'reference.csv'),'predictions_sha256':digest(out/'predictions.csv'),'comparison_sha256':digest(out/'comparison.csv'),'training_date_min':str(d.sample_date.min()),'training_date_max':str(d.sample_date.max()),'fit_lat_min':float(f.latitude.min()),'fit_lat_max':float(f.latitude.max()),'fit_lon_min':float(f.longitude.min()),'fit_lon_max':float(f.longitude.max()),'scene_window_days':60}
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    g=preds[preds.model=='CatBoost calibrated']; fig,ax=plt.subplots(); ax.scatter(g.actual,g.predicted,s=12,alpha=.6); lo=min(g.actual.min(),g.predicted.min()); hi=max(g.actual.max(),g.predicted.max()); ax.plot([lo,hi],[lo,hi],'--'); ax.set(xlabel='Measured-profile SOC stock (tC/ha)',ylabel='Predicted SOC stock (tC/ha)'); fig.tight_layout(); fig.savefig(out/'actual_predicted.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); ax.barh([x['model'] for x in metrics],[x['RMSE'] for x in metrics]); ax.set(xlabel='Spatial CV RMSE (tC/ha)'); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=300); plt.close(fig)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)); print(pd.DataFrame(metrics).to_string(index=False)); print('Model exported:',out)
    return metadata

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('--support',choices=['POINT','FIELD'],default='POINT'); p.add_argument('--out'); a=p.parse_args(); train(a.csv,a.out or ROOT/'research'/'models'/a.support.lower(),a.support)
