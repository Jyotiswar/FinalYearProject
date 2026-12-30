import unittest, tempfile, sys
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone,timedelta
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point,mapping
from pyproj import Transformer
from shapely.ops import transform
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"module1"))
import daily_monitor as dm
from copernicus_client import historical

class MonitorTests(unittest.TestCase):
    def test_duplicate_and_newer_quality(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)
            # 30 m buffer in metric coordinates, converted back to lon/lat.
            f=Transformer.from_crs(4326,32617,always_xy=True).transform
            b=Transformer.from_crs(32617,4326,always_xy=True).transform
            geom=transform(b,transform(f,Point(-80,35)).buffer(30))
            feature={"geometry":mapping(geom),"properties":{"farm_id":"FARM_TEST","area_ha":.28}}
            t=datetime.now(timezone.utc)-timedelta(days=1)
            scene={"id":"new","properties":{"datetime":t.isoformat(),"eo:cloud_cover":10}}
            old={"scene_id":"old","satellite_collection":"sentinel-2-l2a","observation_date":(t-timedelta(days=3)).isoformat()}
            history=[old]; downloads=[]; processed=[]
            def get(path):
                return {"observations":history} if path.endswith("/observations") else feature
            def retrieve(g,s,path,**kwargs):
                downloads.append(s["id"])
                x,y=f(-80,35); path.parent.mkdir(parents=True,exist_ok=True)
                a=np.stack([np.full((20,20),v,dtype="float32") for v in [.05,.1,.15,.5,4]])
                with rasterio.open(path,"w",driver="GTiff",width=20,height=20,count=5,dtype="float32",crs="EPSG:32617",transform=from_origin(x-100,y+100,10,10)) as ds: ds.write(a)
                return {"raster_sha256":"fixture"}
            def process(farm,s,path,crop_name=None):
                processed.append(s["id"])
                history.append({"scene_id":s["id"],"satellite_collection":"sentinel-2-l2a","observation_date":s["properties"]["datetime"]})
                return {"scene_id":s["id"]}
            client=SimpleNamespace(catalog=lambda *a:[scene],retrieve=retrieve)
            proc=SimpleNamespace(mask_generator=SimpleNamespace(generator=True),process_observation=process)
            with patch.object(dm,"directory",lambda:base),patch.object(dm,"get",get):
                a,_=dm.monitor_one("FARM_TEST",client,proc)
                b,_=dm.monitor_one("FARM_TEST",client,proc)
            self.assertEqual(a["status"],"PROCESSED")
            self.assertEqual(b["status"],"NO_NEW_ELIGIBLE_SCENE")
            self.assertEqual(downloads,["new"])
            self.assertEqual(processed,["new"])
            self.assertTrue((base/"monitoring/farms/FARM_TEST.json").exists())
    def test_historical_excludes_sampling_day(self):
        calls=[]
        def catalog(geom,start,end):
            calls.append((start,end));return []
        row={"longitude":-80,"latitude":35,"sample_date":"2021-08-15"}
        with self.assertRaisesRegex(ValueError,"No usable historical"):
            historical(row,60,SimpleNamespace(catalog=catalog))
        self.assertEqual(calls[0][0].date().isoformat(),"2021-06-16")
        self.assertEqual(calls[0][1].date().isoformat(),"2021-08-14")

if __name__=="__main__": unittest.main()
