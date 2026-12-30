"""One daily CDSE check per registered polygon; database is authoritative for de-duplication."""
import argparse, contextlib, hashlib, importlib, json, os, re, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"research"/"copernicus"))
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    load_dotenv(HERE/".env")
except ImportError:
    pass
import requests
from shapely.geometry import shape
from copernicus_client import Client, eligible, utc, iso
from satellite_features import local

def now(): return datetime.now(timezone.utc)
def api(): return os.getenv("GREENLEDGER_FARM_API","http://127.0.0.1:8000").rstrip("/")
def directory(): 
    p=Path(os.getenv("GREENLEDGER_OBSERVATION_DIR","data/observations"))
    return (HERE/p).resolve() if not p.is_absolute() else p
def get(path):
    response=requests.get(api()+path,timeout=(10,60))
    response.raise_for_status()
    return response.json()

def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=True,allow_nan=False),encoding="utf8")
    tmp.replace(path)

@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0,2)
        if f.tell()==0: f.write(b"0"); f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try: yield
            finally: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try: yield
            finally: fcntl.flock(f,fcntl.LOCK_UN)

def save_status(fid,result):
    root=directory()/"monitoring"
    atomic_json(root/"farms"/(fid+".json"),result)
    with (root/"history.jsonl").open("a",encoding="utf8") as f: f.write(json.dumps(result,allow_nan=False)+"\n")

def safe_id(fid):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",fid): raise ValueError("Unexpected farm ID")
    return fid

def monitor_one(fid,client,processor=None,crop=None,dry=False,lookback=90):
    fid=safe_id(str(fid))
    checked=now()
    status={"farm_id":fid,"last_checked_at":iso(checked),"provider":"Copernicus","status":"CHECKING"}
    try:
        path="/api/farms/"+quote(fid,safe="")
        feature=get(path); props=feature["properties"]; geom=shape(feature["geometry"])
        if geom.is_empty or not geom.is_valid or geom.geom_type not in ("Polygon","MultiPolygon"): raise ValueError("Invalid farm polygon")
        if props.get("synthetic"): raise ValueError("Synthetic farms are excluded")
        history=get(path+"/observations")["observations"]
        existing={str(x.get("scene_id")) for x in history if x.get("scene_id")}
        dates=[utc(x["observation_date"]) for x in history if x.get("satellite_collection")=="sentinel-2-l2a" and x.get("observation_date")]
        latest=max(dates,default=None)
        status["previous_acquisition_date"]=iso(latest) if latest else None
        end=checked; start=max(end-timedelta(days=lookback),latest+timedelta(milliseconds=1)) if latest else end-timedelta(days=lookback)
        if start>=end: candidates=[]
        else: candidates=client.catalog(geom,start,end)
        max_cloud=float(os.getenv("S2_MAX_CLOUD_COVER","25"))
        if not 0<=max_cloud<=100: raise ValueError("S2_MAX_CLOUD_COVER must be 0-100")
        scenes=[x for x in eligible(candidates,max_cloud) if x["id"] not in existing and (latest is None or utc(x["properties"]["datetime"])>latest)]
        status.update(catalogue_candidates=len(candidates),new_eligible_candidates=len(scenes))
        if dry:
            status.update(status="DRY_RUN",candidate_scene_ids=[x["id"] for x in scenes[:10]])
            return status,None
        if not scenes:
            status["status"]="NO_NEW_ELIGIBLE_SCENE"
            return status,None
        errors=[]
        for scene in scenes[:10]:
            sid=scene["id"]
            stamp=utc(scene["properties"]["datetime"])
            filename=stamp.strftime("%Y%m%dT%H%M%S")+"_"+hashlib.sha256(sid.encode()).hexdigest()[:16]+".tif"
            image=directory()/"satellite"/fid/filename
            evidence=client.retrieve(geom,scene,image,min_pixels=64,max_cloud=max_cloud)
            try: features,clear=local(image,geom)
            except ValueError as exc:
                errors.append({"scene_id":sid,"reason":str(exc)})
                image.unlink(missing_ok=True)
                continue
            # Persist the raster evidence before expensive segmentation. No model prediction is fabricated.
            atomic_json(image.with_suffix(".json"),{**evidence,"scene_id":sid,"scene_datetime":iso(stamp),
                "catalogue_cloud_cover":scene["properties"]["eo:cloud_cover"],"clear_fraction":clear,
                "features":features,"support_type":"FIELD","feature_version":"CDSE_LAND_10M_V1"})
            # Recheck authoritative DB just before processing.
            if any(x.get("scene_id")==sid or
                   (x.get("satellite_collection")=="sentinel-2-l2a" and utc(x["observation_date"])>=stamp)
                   for x in get(path+"/observations")["observations"]):
                status.update(status="ALREADY_PROCESSED",scene_id=sid)
                return status,None
            mod=processor or importlib.import_module("module1")
            if getattr(mod.mask_generator,"generator",None) is None:
                raise RuntimeError("Real SAM checkpoint unavailable; refusing fallback in scheduled monitoring.")
            farm={"farm_id":fid,"farm_name":props.get("farm_name"),"farmer_name":props.get("farmer_name"),
                  "area_ha":props.get("area_ha"),"geometry_wgs84":geom,"geometry_geojson":feature["geometry"]}
            result=mod.process_observation(farm,scene,image,crop_name=crop)
            # Verify acknowledgement against DB rather than marking a local cache as completed.
            if not any(x.get("scene_id")==sid for x in get(path+"/observations")["observations"]):
                raise RuntimeError("Observation not confirmed by Module 0")
            status.update(status="PROCESSED",scene_id=sid,acquisition_date=iso(stamp),
                          clear_fraction=clear,image_path=str(image),rejected_candidates=errors)
            return status,result
        status.update(status="NO_USABLE_NEW_SCENE",rejected_candidates=errors)
        return status,None
    except Exception as exc:
        status.update(status="ERROR",error=f"{type(exc).__name__}: {exc}")
        return status,None
    finally:
        if not dry: save_status(fid,status)

def run_once(farm_id=None,dry=False,processor=None,crop=None):
    os.chdir(HERE)
    with lock(directory()/"monitoring"/"run.lock"):
        farms=get("/api/farms")["farms"] if farm_id is None else [{"properties":{"farm_id":farm_id}}]
        client=Client()
        records=[]; results=[]
        for f in farms:
            p=f["properties"]
            if p.get("synthetic") or str(p["farm_id"]).startswith("SYNTH_"): continue
            status,result=monitor_one(p["farm_id"],client,processor,crop,dry)
            records.append(status); print(p["farm_id"],status["status"],status.get("error",""),flush=True)
            if result is not None: results.append(result)
        summary={"checked_at":iso(now()),"farms":len(records),"processed":len(results),"errors":sum(s["status"]=="ERROR" for s in records),"records":records}
        if not dry: atomic_json(directory()/"monitoring"/"last_run.json",summary)
        print(json.dumps(summary,indent=2,ensure_ascii=True),flush=True)
        return summary,results

def watch(processor=None,crop=None):
    # Optional in-process mode; do NOT also register a Windows scheduled task.
    hours=float(os.getenv("S2_CHECK_INTERVAL_HOURS","24"))
    if hours<=0: raise ValueError("Invalid interval")
    while True:
        try: run_once(processor=processor,crop=crop)
        except Exception as exc: print(f"Monitoring cycle failed: {exc}",flush=True)
        time.sleep(hours*3600)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--farm-id"); parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    if args.watch:
        if args.farm_id or args.dry_run: parser.error("--watch is for all farms, actual processing")
        watch()
    else:
        summary,_=run_once(args.farm_id,args.dry_run)
        raise SystemExit(1 if summary["errors"] else 0)

if __name__=="__main__": main()
