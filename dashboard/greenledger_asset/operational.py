"""Production-safe integration: legacy artifacts are never used for SOC accounting."""
import hashlib, json, sys
from pathlib import Path
from datetime import date
import pandas as pd
import numpy as np
from shapely.geometry import shape
from pyproj import Geod
ROOT=Path(__file__).resolve().parents[2]; RESEARCH=ROOT/'research'
if str(RESEARCH) not in sys.path: sys.path.insert(0,str(RESEARCH))
from satellite_features import local,support
from train_measured import neighbor, digest


def model_metadata(kind):
    folder=RESEARCH/'models'/kind.lower(); f=folder/'metadata.json'
    if not f.exists(): return None
    m=json.loads(f.read_text());
    if m.get('feature_version')!='CDSE_LAND_10M_V1': raise ValueError('Model trained with different or unspecified spectral preprocessing; retrain with the Copernicus update')
    if m.get('folds_sha256') is None or digest(folder/'folds.csv')!=m.get('folds_sha256'): raise ValueError('Missing or changed spatial fold evidence; retrain with review update')
    if m.get('target')!='SOC_Stock_0_30cm_tC_ha' or m.get('support_type')!=kind or m.get('source_status')!='MEASUREMENT_PROVENANCE_SUPPLIED_NOT_INDEPENDENTLY_VERIFIED': raise ValueError('Incompatible model metadata')
    for name,key in [('model.cbm','model_sha256'),('reference.csv','reference_sha256'),('predictions.csv','predictions_sha256'),('comparison.csv','comparison_sha256')]:
        if digest(folder/name)!=m.get(key): raise ValueError(f'Model evidence hash mismatch: {name}')
    return m

def validation(kind=None):
    for k in ([kind] if kind else ['FIELD','POINT']):
        try:
            m=model_metadata(k)
            if m: return m
        except Exception as e: return {'available':False,'reason':str(e)}
    return {'available':False,'reason':'No measured-data model has been trained. Old unverified validation artifacts are excluded.'}

def points(kind=None):
    m=validation(kind)
    if not m.get('available'): return []
    d=pd.read_csv(RESEARCH/'models'/m['support_type'].lower()/'predictions.csv'); d=d[d.model=='CatBoost calibrated']; return d[['actual','predicted']].to_dict('records')

def evidence_hash(payload): return hashlib.sha256(json.dumps(payload,sort_keys=True,default=str,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def assess(farm_id,farm,observations):
    prop=farm.get('properties',farm); geom=farm.get('geometry'); poly=shape(geom) if geom else None; area=prop.get('area_ha'); centroid=poly.centroid if poly is not None else None
    checks={'farm_polygon_registered':bool(poly is not None and poly.is_valid),'satellite_observation_available':bool(observations),'measured_model_available':False,'model_outperforms_mean':False,'field_support_matches':False,'baseline_soc_documented':False,'uncertainty_available':False,'additionality_documented':False,'leakage_assessed':False,'permanence_assessed':False,'qa_qc_completed':False,'independent_verification':False}
    result={'area_ha':area,'polygon_available':checks['farm_polygon_registered'],'polygon_area_ha':area,'centroid_latitude':centroid.y if centroid else None,'centroid_longitude':centroid.x if centroid else None,'project_soc_tC_ha':None,'baseline_soc_tC_ha':None,'model_name':None,'model_target':None,'status':'ESTIMATE_ONLY','limitations':[],'checks':checks,'official_credits':None}
    if poly is not None:
        ar,per=Geod(ellps='WGS84').geometry_area_perimeter(poly); result.update(polygon_perimeter_km=per/1000,polygon_compactness=4*np.pi*abs(ar)/per**2 if per else None)
    if not checks['farm_polygon_registered']: result['limitations'].append('A registered polygon is required for farm-level assessment.'); return result
    observations=[o for o in observations if o.get('satellite_collection')=='sentinel-2-l2a' and o.get('scene_id') and o.get('observation_date')]
    latest=max(observations,key=lambda x:x.get('observation_date',''),default={}); result['satellite_features']={'scene_id':latest.get('scene_id'),'observation_date':latest.get('observation_date')}
    if not latest: result['limitations'].append('No linked Sentinel-2 observation. Run Module 1.'); return result
    try:
        kind='FIELD' if model_metadata('FIELD') else 'POINT'; m=model_metadata(kind)
        if not m: raise ValueError('No compatible measured SOC model. Train the new research pipeline first.')
        checks['measured_model_available']=True; checks['model_outperforms_mean']=bool(m['outperforms_mean']); checks['field_support_matches']=kind=='FIELD';
        folder=RESEARCH/'models'/kind.lower(); ref=pd.read_csv(folder/'reference.csv'); lat,lon=centroid.y,centroid.x; day=str(latest['observation_date'])[:10]
        if not (m['fit_lat_min']<=lat<=m['fit_lat_max'] and m['fit_lon_min']<=lon<=m['fit_lon_max']): raise ValueError('Farm lies outside fitting-data geographic bounding box')
        row={'profile_id':farm_id,'latitude':lat,'longitude':lon,'sample_date':day,'support_type':kind,'geometry_json':geom}
        image=Path(latest['image_path']); image=image if image.is_absolute() else ROOT/'module1'/image
        sidecar=image.with_suffix('.json')
        if not sidecar.exists(): raise ValueError('Satellite acquisition evidence sidecar is missing; run daily monitor')
        e=json.loads(sidecar.read_text())
        if e.get('scene_id')!=latest.get('scene_id') or e.get('raster_sha256')!=digest(image): raise ValueError('Satellite scene/raster evidence mismatch')
        features,clear=local(image,support(row)); n=neighbor(row,ref); values={**features,**n}; from catboost import CatBoostRegressor
        model=CatBoostRegressor(); model.load_model(str(folder/'model.cbm')); pred=max(0,float(model.predict(pd.DataFrame([values])[m['feature_columns']])[0])); radius=m['calibration_radius_tC_ha']; lower=max(0,pred-radius); upper=pred+radius
        result.update(model_name='CatBoost spatial + Sentinel-2',model_target=m['target'],model_version=m['model_sha256'][:12],model_uses_spatial_neighbour_features=True,model_validation_mae_tC_ha=m['mae_tC_ha'],model_validation_rmse_tC_ha=m['rmse_tC_ha'],model_validation_r2=m['r2'],spatial_neighbor_count=n['neighbor_count'],nearest_neighbor_km=None if np.isnan(n['nearest_distance_km']) else n['nearest_distance_km'],spatial_weighted_soc_tC_ha=None if np.isnan(n['neighbor_soc_weighted_mean']) else n['neighbor_soc_weighted_mean'],neighbor_reference_quality=m['source_status'],satellite_features={**result['satellite_features'],**features,'clear_fraction':clear},prediction_support=kind,contextual_soc_tC_ha=pred,soc_prediction_lower_tC_ha=lower,soc_prediction_upper_tC_ha=upper,uncertainty_source='Separate spatial group calibration, empirical 90% target',prediction_interval_coverage=m['coverage'],model_provenance=m,reference_sha256=m['reference_sha256'],image_sha256=digest(image))
        checks['uncertainty_available']=True
        if kind=='FIELD' and m['outperforms_mean'] and n['neighbor_count']>0: result['project_soc_tC_ha']=pred
        else: result['limitations'].append('Contextual prediction only: point support, lack of nearby references, or validation not better than mean baseline prevents farm-stock calculation.')
        result['limitations'].append('Prediction interval describes model residuals, not verified uncertainty in SOC change. Model transfer across space/time is not certified.')
    except Exception as exc: result['limitations'].append(str(exc))
    return result
