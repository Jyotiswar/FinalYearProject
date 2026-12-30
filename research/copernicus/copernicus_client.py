"""CDSE Sentinel Hub Catalogue + Process API; secrets come from local environment."""
import os, time, math, json, hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import rasterio
from rasterio.io import MemoryFile
from shapely.geometry import mapping
from shapely.ops import transform
from pyproj import Transformer
from satellite_features import local, support, utm

SOURCE="Copernicus Sentinel-2 L2A"
COLLECTION="sentinel-2-l2a"
TOKEN="https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOG="https://sh.dataspace.copernicus.eu/catalog/v1/search"
PROCESS="https://sh.dataspace.copernicus.eu/process/v1"
EVALSCRIPT="""//VERSION=3
function setup() {
  return {input:[{bands:["B02","B03","B04","B08","SCL","dataMask"],
                  units:["REFLECTANCE","REFLECTANCE","REFLECTANCE","REFLECTANCE","DN","DN"]}],
          output:{bands:5,sampleType:"FLOAT32"}};
}
function evaluatePixel(s) {
  return [s.B02,s.B03,s.B04,s.B08,s.dataMask ? s.SCL : 0];
}"""

def utc(s):
    d=datetime.fromisoformat(str(s).replace("Z","+00:00"))
    if d.tzinfo is None: raise ValueError("Timestamp must include time zone")
    return d.astimezone(timezone.utc)

def iso(d): return d.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")

class Client:
    def __init__(self):
        try:
            from dotenv import load_dotenv
            root=Path(__file__).resolve().parents[2]
            load_dotenv(root/".env")
            load_dotenv(root/"module1"/".env")
        except ImportError:
            pass
        self.id=os.getenv("CDSE_CLIENT_ID")
        self.secret=os.getenv("CDSE_CLIENT_SECRET")
        if not self.id or not self.secret: raise RuntimeError("Set CDSE_CLIENT_ID and CDSE_CLIENT_SECRET locally.")
        self.session=requests.Session()
        self.session.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=2,status_forcelist=[429,500,502,503,504],allowed_methods=["POST"],respect_retry_after_header=True)))
        self.access=None; self.expiry=0
    def token(self):
        if not self.access or time.monotonic()>=self.expiry-30:
            response=self.session.post(TOKEN,data={"grant_type":"client_credentials","client_id":self.id,"client_secret":self.secret},timeout=(15,60))
            response.raise_for_status(); j=response.json()
            self.access=j["access_token"]; self.expiry=time.monotonic()+int(j.get("expires_in",300))
        return self.access
    def post(self,url,payload,accept):
        for _ in range(2):
            res=self.session.post(url,json=payload,headers={"Authorization":"Bearer "+self.token(),"Accept":accept},timeout=(20,300))
            if res.status_code!=401: break
            self.access=None
        res.raise_for_status()
        return res
    def catalog(self,geom,start,end):
        payload={"collections":[COLLECTION],"intersects":mapping(geom),"datetime":iso(start)+"/"+iso(end),"limit":100}
        scenes={}; seen=set()
        for page in range(30):
            result=self.post(CATALOG,payload,"application/geo+json").json()
            for item in result.get("features",[]):
                if item.get("id") and item.get("properties",{}).get("datetime"):
                    stamp=utc(item["properties"]["datetime"])
                    if start<=stamp<=end: scenes[item["id"]]=item
            nxt=result.get("context",{}).get("next")
            if nxt is None: break
            if str(nxt) in seen: raise RuntimeError("Repeated catalogue cursor")
            seen.add(str(nxt)); payload["next"]=nxt
        else: raise RuntimeError("Catalogue page limit exceeded; shorten search window")
        return sorted(scenes.values(),key=lambda x:utc(x["properties"]["datetime"]),reverse=True)
    def retrieve(self,geom,scene,path,min_pixels=0,max_cloud=100):
        stamp=utc(scene["properties"]["datetime"])
        epsg=utm(geom.centroid.x,geom.centroid.y)
        g=transform(Transformer.from_crs(4326,epsg,always_xy=True).transform,geom)
        x0,y0,x1,y1=g.bounds
        x0=math.floor(x0/10)*10; y0=math.floor(y0/10)*10
        x1=math.ceil(x1/10)*10; y1=math.ceil(y1/10)*10
        # Extend the rectangular image for SAM context but assess only the polygon.
        for axis in [0,1]:
            if axis==0 and x1-x0<min_pixels*10:
                extra=math.ceil((min_pixels*10-(x1-x0))/20)*10; x0-=extra; x1+=extra
            if axis==1 and y1-y0<min_pixels*10:
                extra=math.ceil((min_pixels*10-(y1-y0))/20)*10; y0-=extra; y1+=extra
        w,h=round((x1-x0)/10),round((y1-y0)/10)
        if not 0<w<=2500 or not 0<h<=2500 or w*h>2_000_000:
            raise ValueError("AOI exceeds safe raster size; tiled processing is needed")
        # Process API selects data by AOI and acquisition time, not product ID.
        start=stamp-timedelta(seconds=1); end=stamp+timedelta(seconds=1)
        payload={"input":{"bounds":{"bbox":[x0,y0,x1,y1],"properties":{"crs":f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"}},
                   "data":[{"type":COLLECTION,"dataFilter":{"timeRange":{"from":iso(start),"to":iso(end)},"maxCloudCoverage":max_cloud,"mosaickingOrder":"leastCC"},
                            "processing":{"upsampling":"NEAREST","downsampling":"NEAREST","harmonizeValues":True}}]},
                 "output":{"width":w,"height":h,"responses":[{"identifier":"default","format":{"type":"image/tiff"}}]},"evalscript":EVALSCRIPT}
        res=self.post(PROCESS,payload,"image/tiff")
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        with MemoryFile(res.content) as mem:
            with mem.open() as src:
                if src.count!=5 or src.crs is None or src.width!=w or src.height!=h: raise ValueError("Unexpected Process API raster")
        tmp=path.with_suffix(".tmp"); tmp.write_bytes(res.content); tmp.replace(path)
        return {"process_window_start":iso(start),"process_window_end":iso(end),"request_sha256":hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),"raster_sha256":hashlib.sha256(res.content).hexdigest()}

def acquisition_key(scene):
    return utc(scene["properties"]["datetime"]).isoformat()

def eligible(scenes,max_cloud):
    # Exclude tiles with missing cloud estimates; assess actual land-clear pixels later.
    seen=set()
    for scene in scenes:
        c=scene["properties"].get("eo:cloud_cover")
        key=acquisition_key(scene)
        if not isinstance(c,(float,int)) or not 0<=c<=max_cloud or key in seen: continue
        seen.add(key); yield scene

def historical(row,lookback=60,client=None):
    import tempfile
    client=client or Client()
    geom=support(row)
    # No timestamp is given for field sampling: exclude the sampling day to avoid look-ahead.
    end=datetime.fromisoformat(str(row["sample_date"])[:10]).replace(tzinfo=timezone.utc)-timedelta(milliseconds=1)
    start=end.replace(hour=0,minute=0,second=0,microsecond=0)-timedelta(days=lookback-1)
    scenes=client.catalog(geom,start,end)
    max_cloud=float(os.getenv("S2_MAX_CLOUD_COVER","25"))
    if not 0<=max_cloud<=100: raise ValueError("S2_MAX_CLOUD_COVER must be 0-100")
    errors=[]
    with tempfile.TemporaryDirectory() as td:
        for scene in list(eligible(scenes,max_cloud))[:20]:
            try:
                path=Path(td)/"scene.tif"
                evidence=client.retrieve(geom,scene,path,max_cloud=max_cloud)
                features,clear=local(path,geom)
                return {**features,**evidence,"scene_id":scene["id"],"scene_date":str(scene["properties"]["datetime"])[:10],
                        "scene_datetime":scene["properties"]["datetime"],"clear_fraction":clear,"satellite_source":SOURCE,
                        "satellite_collection":COLLECTION,"scene_cloud_cover":scene["properties"]["eo:cloud_cover"],
                        "asset_urls_json":json.dumps({"catalog":CATALOG,"process":PROCESS}),"asset_calibration_json":json.dumps({"units":"REFLECTANCE","harmonizeValues":True,"resampling":"NEAREST"})}
            except (ValueError,rasterio.errors.RasterioError) as exc: errors.append(str(exc))
    raise ValueError("No usable historical acquisition: "+"; ".join(errors[:3]))
