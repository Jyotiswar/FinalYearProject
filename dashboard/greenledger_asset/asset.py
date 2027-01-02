"""Dashboard summary; estimates require measured-model evidence, never legacy demo inputs."""
from datetime import datetime, timezone, date
import hashlib, json, math
from pathlib import Path

def _num(x):
    try:
        n=float(x)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError): return None

def area_ha_from_farm(farm):
    props=farm.get('properties',farm)
    for key in ('area_ha','farm_area_ha','geodesic_area_ha'):
        n=_num(props.get(key))
        if n is not None and n>0: return n
    return None

def digest_json(d): return hashlib.sha256(json.dumps(d,sort_keys=True,default=str,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def baseline_evidence(farm_id,farm,record,folder,observation_date):
    """Local baseline provenance gate; documentary evidence is not independent verification."""
    if not isinstance(record,dict) or not record: raise ValueError('Measured baseline evidence not supplied')
    if folder is None: raise ValueError('Baseline evidence directory not supplied')
    expected={'farm_id':farm_id,'geometry_sha256':digest_json(farm.get('geometry')),
              'target':'SOC_Stock_0_30cm_tC_ha','sampling_design':'REPRESENTATIVE_FIELD_COMPOSITE',
              'stock_basis':'FIXED_DEPTH_0_30_CM'}
    if any(record.get(k)!=v for k,v in expected.items()): raise ValueError('Baseline farm, polygon, target or support does not match')
    value=_num(record.get('soc_tC_ha')); stamp=date.fromisoformat(record['sample_date'])
    if value is None or value<0 or not record.get('source_reference') or stamp>=date.fromisoformat(str(observation_date)[:10]):
        raise ValueError('Baseline value, date or source invalid')
    folder=Path(folder).resolve(); path=(folder/record['document']).resolve()
    if not path.is_relative_to(folder) or not path.is_file(): raise ValueError('Baseline evidence file unavailable')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record.get('document_sha256'): raise ValueError('Baseline document hash mismatch')
    return value

def build_carbon_asset(farm_id,farm,observations,inputs=None,*,assessment=None,baseline=None,baseline_dir=None):
    # inputs retained for backwards compatibility but untrusted pre-filled quantities are never used.
    props=farm.get('properties',farm)
    area=area_ha_from_farm(farm)
    observations=[o for o in observations if o.get('observation_date') and o.get('satellite_collection')=='sentinel-2-l2a' and o.get('scene_id')]
    observations.sort(key=lambda o:str(o['observation_date']))
    latest=observations[-1] if observations else {}
    a=assessment or {}
    checks=dict(a.get('checks',{})); limitations=list(a.get('limitations',[]))
    if not a: limitations.append('No measured SOC model assessment. Legacy demonstration quantities excluded.')
    ndvi=_num(latest.get('mean_ndvi'))
    if ndvi is not None and not -1<=ndvi<=1: ndvi=None
    cov=_num(latest.get('vegetation_coverage_pct'))
    if cov is not None and not 0<=cov<=100: cov=None
    # Never substitute contextual POINT prediction or an arbitrary asset_inputs.json value.
    project=_num(a.get('project_soc_tC_ha'))
    if not (a.get('prediction_support')=='FIELD' and checks.get('field_support_matches')
            and checks.get('model_outperforms_mean') and checks.get('measured_model_available')
            and a.get('model_target')=='SOC_Stock_0_30cm_tC_ha' and project is not None and project>=0):
        project=None
    base=change=co2=None
    if project is not None:
        try:
            base=baseline_evidence(farm_id,farm,baseline,baseline_dir,latest.get('observation_date'))
            checks['baseline_soc_documented']=True
            change=project-base
            if area is not None: co2=change*area*44/12
            limitations.append('Signed fixed-depth model-based stock difference only; not verified net sequestration. Equivalent-soil-mass and GHG accounting may be required.')
        except (ValueError,KeyError,TypeError,OSError) as e: limitations.append(str(e))
    else: limitations.append('No eligible field-support stock prediction; farm carbon outcome withheld.')
    checks['independent_verification']=False
    checks['official_credit_issuance']=False
    result=dict(result_type='GREENLEDGER_CARBON_ASSET_ESTIMATE',farm_id=farm_id,farm_name=props.get('farm_name'),
                area_ha=area,latest_mean_ndvi=ndvi,latest_vegetation_coverage_pct=cov,
                ndvi_observation_count=len(observations),baseline_soc_tC_ha=base,project_soc_tC_ha=project,
                soc_change_tC_ha=change,estimated_removal_tCO2e=co2,conservative_removal_tCO2e=None,uncertainty_pct=None,
                carbon_score_100=max(0,ndvi)*100 if ndvi is not None else None,
                carbon_score_definition='Unitless greenness index; not carbon mass',
                status='ESTIMATE_ONLY' if project is not None else 'VEGETATION_ONLY',official_credits=None,
                checks=checks,limitations=limitations,generated_at=datetime.now(timezone.utc).isoformat())
    for key in ('model_name','model_version','model_target','prediction_support','contextual_soc_tC_ha',
                'soc_prediction_lower_tC_ha','soc_prediction_upper_tC_ha','model_validation_mae_tC_ha',
                'model_validation_rmse_tC_ha','model_validation_r2','spatial_neighbor_count','nearest_neighbor_km',
                'spatial_weighted_soc_tC_ha','prediction_interval_coverage','image_sha256','reference_sha256','satellite_features'):
        result[key]=a.get(key)
    result['evidence_sha256']=digest_json(result)
    return result
