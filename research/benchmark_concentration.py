"""Exploratory leave-one-site-out NEON concentration benchmark; never a stock model."""
import argparse, hashlib, json, platform, importlib.metadata as im
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from train_measured import model
from feature_schema import SPECTRAL

ROOT = Path(__file__).resolve().parent
TARGET = 'organic_carbon_pct'
BANDS = ['blue_mean','green_mean','red_mean','nir_mean']

def run(csv, out):
    csv, out = Path(csv), Path(out)
    manifest = json.loads((csv.parent/'fusion_manifest.json').read_text())
    raw=csv.read_bytes(); sha = hashlib.sha256(raw).hexdigest()
    # Git may normalize CSV line endings; accept only an exact hash after CRLF restoration.
    windows_sha=hashlib.sha256(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')).hexdigest()
    if manifest['fusion_sha256'] not in (sha,windows_sha) or manifest['target'] != TARGET:
        raise ValueError('Input does not match concentration fusion manifest')
    d = pd.read_csv(csv)
    if (d.profile_id.isna().any() or d.profile_id.duplicated().any() or d.siteID.isna().any()
        or not d.target_type.eq('SOC_CONCENTRATION_PERCENT_ONLY').all()
        or not d.source_kind.eq('NEON_MEASURED_CONCENTRATION').all()
        or not d.support_type.eq('POINT').all() or not d.satellite_source.eq('Copernicus Sentinel-2 L2A').all()
        or not d.clear_fraction.between(.7,1).all()
        or not d.coordinate_uncertainty_m.between(0,30).all()
        or not d[TARGET].between(0,100).all() or not np.isfinite(d[SPECTRAL+[TARGET]]).all().all()):
        raise ValueError('Invalid measured concentration evidence')
    delta = (pd.to_datetime(d.sample_date)-pd.to_datetime(d.scene_date)).dt.days
    if not delta.between(1,60).all() or d.siteID.nunique()<3: raise ValueError('Temporal or site evidence insufficient')
    configs = {'Mean':SPECTRAL,'Ridge':SPECTRAL,'Random Forest bands':BANDS,'Random Forest':SPECTRAL}
    skipped = {}
    for name, mod in [('CatBoost','catboost'),('XGBoost','xgboost'),('LightGBM','lightgbm')]:
        try: im.version(mod)
        except im.PackageNotFoundError: skipped[name] = 'Package not installed'; continue
        configs[name] = SPECTRAL
        if name=='CatBoost': configs['CatBoost bands'] = BANDS
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for tr,te in LeaveOneGroupOut().split(d, groups=d.siteID):
        fit, test = d.iloc[tr], d.iloc[te]
        for name, cols in configs.items():
            if name=='Mean': pred = np.full(len(test),fit[TARGET].mean())
            else:
                base = name.removesuffix(' bands')
                pred = np.maximum(0,model(base).fit(fit[cols],fit[TARGET]).predict(test[cols]))
            rows.extend(dict(profile_id=i,site=s,model=name,actual=a,predicted=p)
                        for i,s,a,p in zip(test.profile_id,test.siteID,test[TARGET],pred))
    preds = pd.DataFrame(rows)
    def metrics(g):
        return dict(rows=len(g),MAE_percentage_points=mean_absolute_error(g.actual,g.predicted),
                    RMSE_percentage_points=mean_squared_error(g.actual,g.predicted)**.5,
                    R2=r2_score(g.actual,g.predicted) if len(g)>1 and g.actual.nunique()>1 else None)
    overall = pd.DataFrame([dict(model=n,**metrics(g)) for n,g in preds.groupby('model',sort=False)])
    by_site = pd.DataFrame([dict(model=n,site=s,**metrics(g)) for (n,s),g in preds.groupby(['model','site'])])
    preds.to_csv(out/'predictions.csv',index=False)
    overall.to_csv(out/'comparison.csv',index=False)
    by_site.to_csv(out/'per_site.csv',index=False)
    meta = dict(status='EXPLORATORY_CONCENTRATION_ONLY',target=TARGET,unit='percent; errors in percentage points',
                evaluation='Leave-one-NEON-site-out; fixed hyperparameters; no target neighbors',source_sha256=sha,original_manifest_sha256=manifest['fusion_sha256'],line_endings_restored=sha!=manifest['fusion_sha256'],
                rows=len(d),sites=d.siteID.value_counts().to_dict(),models=configs,skipped=skipped,
                python=platform.python_version(),packages={p:im.version(p) for p in ['numpy','pandas','scikit-learn','matplotlib']},
                limitations=['Six sites; small, geographically limited dataset. Not stock, field-level prediction or carbon-change validation.',
                             'Prior fusion CSV provenance checked; original satellite rasters not independently re-acquired.',
                             'No temporal feature ablation: each profile has only one matched scene.'],
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,3.8)); ax.barh(overall.model,overall.RMSE_percentage_points); ax.invert_yaxis()
    ax.set_xlabel('Held-site RMSE (percentage points)'); ax.set_title('Exploratory NEON SOC concentration'); fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=240); plt.close(fig)
    meta['artifacts']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='manifest.json'}
    (out/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(overall.to_string(index=False)); print('Skipped:',skipped); return overall

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,default=ROOT/'copernicus/output_pilot_v2/fusion.csv')
    p.add_argument('--out',type=Path,default=ROOT/'results/concentration_exploratory')
    a=p.parse_args(); run(a.csv,a.out)
