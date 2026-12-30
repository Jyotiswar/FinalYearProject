"""Resumable satellite matching for GreenLedger NEON observations.
Point-based concentration research only, unless a separately measured stock CSV is supplied.
"""
import argparse
import os
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
from satellite_features import support, local, FEATURES
from copernicus_client import Client, historical, SOURCE

BASE=Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv
    load_dotenv(BASE.parents[1]/".env")
    load_dotenv(BASE.parents[1]/"module1"/".env")
except ImportError:
    pass
CANDIDATES={
    "agricultural":BASE/"data/neon_agricultural_0_30cm_satellite_candidates.csv",
    "all":BASE/"data/neon_0_30cm_single_core_satellite_candidates.csv"
}
EXTRA=FEATURES+["scene_id","scene_date","clear_fraction","satellite_source","satellite_collection","scene_cloud_cover","asset_urls_json","asset_calibration_json"]
LOOKBACK=60

def atomic_csv(frame,path):
    tmp=path.with_suffix(path.suffix+".tmp")
    frame.to_csv(tmp,index=False)
    tmp.replace(path)

def atomic_json(value,path):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2),encoding="utf-8")
    tmp.replace(path)

def prepare(path,scope):
    d=pd.read_csv(path)
    required={"profile_id","latitude","longitude","sample_date","support_type","source_reference","source_kind"}
    if required-set(d): raise ValueError(f"Missing columns: {required-set(d)}")
    if d.profile_id.isna().any() or d.profile_id.astype(str).duplicated().any():
        raise ValueError("Missing/duplicate IDs")
    d["profile_id"]=d.profile_id.astype(str)
    d["sample_date"]=pd.to_datetime(d.sample_date,format="%Y-%m-%d",errors="raise")
    if d.sample_date.isna().any() or (d.sample_date<pd.Timestamp("2017-04-01")).any():
        raise ValueError("Missing/pre-2017-04-01 date: filter before matching")
    d["sample_date"]=d.sample_date.dt.strftime("%Y-%m-%d")
    for c in ["latitude","longitude"]: d[c]=pd.to_numeric(d[c],errors="raise")
    if not (d.latitude.between(-80,84)&d.longitude.between(-180,180)).all():
        raise ValueError("Unsupported coordinates")
    if "coordinate_uncertainty_m" not in d or not pd.to_numeric(d.coordinate_uncertainty_m,errors="coerce").between(0,30).all():
        raise ValueError("Point support requires documented coordinate uncertainty <=30 m")
    if scope=="stock":
        if "target_type" not in d or not d.target_type.eq("SOC_STOCK_TC_HA").all(): raise ValueError("Explicit stock target type required")
        if "stock_quality" in d and not d.stock_quality.eq("DOCUMENTED_FRAGMENT_VOLUME").all(): raise ValueError("Derived fragment volumes excluded from primary benchmark")
        if "soc_tC_ha" not in d or not d.source_kind.isin(["MEASURED_LAB","WOSIS_MEASURED"]).all():
            raise ValueError("Measured SOC stock and provenance required; concentration cannot be substituted")
        stock=pd.to_numeric(d.soc_tC_ha,errors="raise")
        if not (np.isfinite(stock)&(stock>=0)).all(): raise ValueError("Invalid stock")
    else:
        if not (d.target_type=="SOC_CONCENTRATION_PERCENT_ONLY").all() or "soc_tC_ha" in d:
            raise ValueError("Concentration-only source expected")
        if not d.organic_carbon_pct.between(0,100,inclusive="right").all():
            raise ValueError("Invalid carbon concentration")
    if d.source_reference.isna().any() or d.source_reference.astype(str).str.contains("synthetic|simulated|demo",case=False).any():
        raise ValueError("Missing/invalid source references")
    # Deterministic site-balanced order to make a pilot less geographically concentrated.
    if "siteID" in d:
        d=d.sort_values([c for c in ["siteID","plotID","sample_date","profile_id"] if c in d])
        d["_rank"]=d.groupby("siteID").cumcount()
        d=d.sort_values(["_rank","siteID"]).drop(columns="_rank")
    return d.reset_index(drop=True)

def run(path,out,scope,limit=None,retry_failed=False,dry_run=False,manifest_path=None):
    d=prepare(path,scope)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    target="soc_tC_ha" if scope=="stock" else "organic_carbon_pct"
    config={"input_sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "scope":scope,"target":target,"lookback_days":LOOKBACK,
            "point_radius_m":30,"minimum_clear_fraction":0.70,"valid_scl_classes":[4,5],"collection":"sentinel-2-l2a","provider":"Copernicus","strictly_before_sampling_day":True,"max_catalogue_cloud_pct":float(os.getenv("S2_MAX_CLOUD_COVER","25")),"client_sha256":hashlib.sha256((BASE/"copernicus_client.py").read_bytes()).hexdigest(),
            "manifest_sha256":hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest() if manifest_path else None,
            "feature_code_sha256":hashlib.sha256((BASE/"satellite_features.py").read_bytes()).hexdigest()}
    conf=out/"configuration.json"
    if conf.exists() and json.loads(conf.read_text())!=config:
        raise ValueError("Output directory belongs to different data/settings; choose a new --out")
    if not conf.exists(): atomic_json(config,conf)
    matched_path=out/"matched.csv"; reject_path=out/"rejected.csv"
    matched=pd.read_csv(matched_path,dtype={"profile_id":str}) if matched_path.exists() else pd.DataFrame(columns=list(d.columns)+EXTRA)
    rejected=pd.read_csv(reject_path,dtype={"profile_id":str}) if reject_path.exists() else pd.DataFrame(columns=["profile_id","reason"])
    if matched.profile_id.duplicated().any() or not matched.profile_id.isin(d.profile_id).all():
        raise ValueError("Invalid checkpoint")
    rejected=rejected[~rejected.profile_id.isin(matched.profile_id)].copy()
    manifest=None
    if manifest_path:
        manifest=pd.read_csv(manifest_path,dtype={"profile_id":str}).set_index("profile_id",verify_integrity=True)
        if not {"image_path","scene_id","scene_date"}.issubset(manifest.columns):
            raise ValueError("Manifest requires profile_id,image_path,scene_id,scene_date")
    queue=d[~d.profile_id.isin(matched.profile_id)]
    if not retry_failed: queue=queue[~queue.profile_id.isin(rejected.profile_id)]
    if limit is not None: queue=queue.head(limit)
    atomic_csv(d,out/"candidate_queue.csv")
    if not matched_path.exists(): atomic_csv(matched,matched_path)
    if not reject_path.exists(): atomic_csv(rejected,reject_path)
    print(f"Candidates={len(d)}, matched={len(matched)}, previously rejected={len(rejected)}, this run={len(queue)}")
    if dry_run:
        print("Dry run: no imagery acquired")
        return
    client=Client() if manifest is None and len(queue) else None
    for _,r in queue.iterrows():
        fid=r.profile_id
        try:
            if manifest is None:
                result=historical(r.to_dict(),LOOKBACK,client)
            else:
                m=manifest.loc[fid]
                p=Path(str(m.image_path))
                if not p.is_absolute(): p=Path(manifest_path).resolve().parent/p
                f,q=local(p,support(r.to_dict()))
                result={**f,"scene_id":m.scene_id,"scene_date":m.scene_date,"clear_fraction":q,
                        "satellite_source":"Local Sentinel-2 L2A reflectance TIFF"}
            if not result.get("scene_id") or pd.isna(result["scene_id"]):
                raise ValueError("Missing scene identifier")
            delta=(pd.Timestamp(r.sample_date)-pd.Timestamp(result["scene_date"])).days
            if not 0<=delta<=LOOKBACK or not 0.70<=float(result["clear_fraction"])<=1:
                raise ValueError("Invalid temporal/pixel match")
            if not np.isfinite([result[k] for k in FEATURES]).all(): raise ValueError("Non-finite predictors")
            new=pd.DataFrame([{**r.to_dict(),**result}])
            matched=pd.concat([matched,new],ignore_index=True) if len(matched) else new
            atomic_csv(matched,matched_path)
            rejected=rejected[rejected.profile_id!=fid]
            print(f"MATCHED {fid} ({delta} days)",flush=True)
        except Exception as e:
            import requests
            if isinstance(e, requests.RequestException):
                raise RuntimeError("Acquisition interrupted; rerun to resume. Check CDSE credentials, quota and connection.") from e
            rejected=rejected[rejected.profile_id!=fid]
            rejected=pd.concat([rejected,pd.DataFrame([{"profile_id":fid,"reason":str(e)}])],ignore_index=True)
            print(f"REJECTED {fid}: {e}",flush=True)
        atomic_csv(rejected,reject_path)
    summary={**config,"candidates":len(d),"matched":len(matched),"rejected":len(rejected),
             "not_attempted":int((~d.profile_id.isin(pd.concat([matched.profile_id,rejected.profile_id]))).sum()),
             "matched_sites":int(matched.siteID.nunique()) if "siteID" in matched else None,
             "matched_plots":int(matched.plotID.nunique()) if "plotID" in matched else None}
    atomic_json(summary,out/"summary.json")
    print(json.dumps(summary,indent=2))
    if not len(matched): raise SystemExit("No successful matches: inspect rejected.csv, retry after resolving the problem.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",choices=["agricultural","all","stock"],default="agricultural")
    p.add_argument("--profiles",type=Path,help="Normalized measured stock CSV for --scope stock")
    p.add_argument("--out",type=Path)
    p.add_argument("--limit",type=int,help="Maximum new attempts this invocation")
    p.add_argument("--retry-failed",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--local-manifest",type=Path)
    a=p.parse_args()
    if a.scope=="stock" and not a.profiles: p.error("--scope stock requires --profiles")
    if a.scope!="stock" and a.profiles: p.error("--profiles is reserved for stock input")
    if a.limit is not None and a.limit<1: p.error("--limit must be positive")
    run(a.profiles or CANDIDATES[a.scope],a.out or BASE/"outputs"/a.scope,a.scope,a.limit,a.retry_failed,a.dry_run,a.local_manifest)
