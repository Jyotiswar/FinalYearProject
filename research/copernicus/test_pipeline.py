import unittest,tempfile,json
from pathlib import Path
import numpy as np,pandas as pd
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer
from prepare_initial import load,prep,inspect,mass_to_volume
from match_satellite import run,CANDIDATES
from fuse_satellite import finalize
from satellite_features import utm

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()
    def test_profile(self):
        root=self.root
        tables={
            'spc_perplot':[dict(pitID='P1',siteID='SITE',plotID='PL1',collectDate='2019-06-01')],
            'spc_perhorizon':[dict(pitID='P1',horizonID='H1',horizonTopDepth=0,horizonBottomDepth=10),dict(pitID='P1',horizonID='H2',horizonTopDepth=10,horizonBottomDepth=40)],
            'spc_bulkdensity':[dict(horizonID=h,bulkDensThirdBar=1.3) for h in ['H1','H2']],
            'spc_particlesize':[dict(horizonID=h,biogeoIDnrcs=h,biogeoCode='A',coarseFrag2To5=50,coarseFrag5To20=50) for h in ['H1','H2']],
            'spc_biogeochem':[dict(horizonID=h,biogeoIDnrcs=h,biogeoCode='A',organicCPercent=v) for h,v in [('H1',2),('H2',1)]],
        }
        import zipfile,io
        inner=io.BytesIO()
        with zipfile.ZipFile(inner,'w') as z:
            for k,v in tables.items(): z.writestr(k+'.csv',pd.DataFrame(v).to_csv(index=False))
        archive=root/'fixture.zip'
        with zipfile.ZipFile(archive,'w') as z: z.writestr('site/month.zip',inner.getvalue())
        c=json.loads((Path(__file__).parent/'initial_config_template.json').read_text())
        c.update(schema_reviewed=True,organic_carbon_definition_confirmed=True,bulk_density_fine_earth_g_cm3_confirmed=True,carbon_field='organicCPercent',carbon_unit='percent',depth_reference='mineral_surface')
        coarse=root/'coarse.csv'; loc=root/'loc.csv'
        pd.DataFrame([dict(horizonID=h,total_coarse_volume_pct=10,source_reference='TEST_ONLY') for h in ['H1','H2']]).to_csv(coarse,index=False)
        pd.DataFrame([dict(pitID='P1',latitude=35,longitude=-80,coordinate_uncertainty_m=5,source_reference='TEST_ONLY')]).to_csv(loc,index=False)
        t,v=load(archive); inspect(t,v,root/'out'); summary=prep(t,c,root/'out',coarse,loc)
        self.assertEqual(summary['satellite_candidates'],1)
        d=pd.read_csv(root/'out/stock_satellite_candidates.csv')
        self.assertAlmostEqual(d.soc_tC_ha.iloc[0],46.8)
        self.assertEqual(summary['complete_stock_profiles'],1)
        summary=prep(t,c,root/'no_cf',None,loc)
        self.assertEqual(summary['complete_stock_profiles'],0)
        # Explicit gap must not be interpolated.
        t['spc_perhorizon'].loc[t['spc_perhorizon'].horizonID=='H2','horizonTopDepth']='12'
        self.assertEqual(prep(t,c,root/'gap',coarse,loc)['complete_stock_profiles'],0)
    def test_fusion_local_and_resume(self):
        root=self.root; source=CANDIDATES['agricultural']
        d=pd.read_csv(source).iloc[:1]; profile=root/'profile.csv'; d.to_csv(profile,index=False)
        r=d.iloc[0]; crs=utm(r.longitude,r.latitude)
        x,y=Transformer.from_crs(4326,crs,always_xy=True).transform(r.longitude,r.latitude)
        a=np.stack([np.full((20,20),v,dtype='float32') for v in [.05,.1,.15,.5,4]])
        tif=root/'test.tif'
        with rasterio.open(tif,'w',driver='GTiff',width=20,height=20,count=5,dtype='float32',crs=f'EPSG:{crs}',transform=from_origin(x-100,y+100,10,10)) as ds: ds.write(a)
        manifest=root/'manifest.csv'
        pd.DataFrame([dict(profile_id=r.profile_id,image_path=tif.name,scene_id='TEST_FIXTURE',scene_date=r.sample_date)]).to_csv(manifest,index=False)
        run(profile,root/'matched','agricultural',manifest_path=manifest)
        meta=finalize(profile,root/'matched','agricultural')
        self.assertEqual(meta['rows'],1); self.assertFalse(meta['live_only'])
        self.assertEqual(meta['target'],'organic_carbon_pct')
        d=pd.read_csv(root/'matched/fusion.csv')
        self.assertAlmostEqual(d.ndvi_mean.iloc[0],(.5-.15)/(.5+.15),places=5)
        run(profile,root/'matched','agricultural',manifest_path=manifest)
        self.assertEqual(len(pd.read_csv(root/'matched/matched.csv')),1)
        self.assertNotIn('organic_carbon_pct',meta['predictors'])
    def test_mass_conversion(self):
        self.assertAlmostEqual(mass_to_volume(.1,1.3,2.65),(.1/2.65)/(.1/2.65+.9/1.3))

if __name__=='__main__': unittest.main()
