import sys, unittest, tempfile, json, hashlib
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'research', ROOT/'dashboard', ROOT/'mrv'):
    sys.path.insert(0,str(path))
from feature_schema import FEATURES
from train_measured import validate_input, neighbor
from evaluate_segmentation import counts,metrics
from prepare_measured_layers import profile_stock
from historical_farm_monitor import months, aggregate
from greenledger_asset.asset import build_carbon_asset, digest_json
from greenledger_mrv.soc import soc_stock_tC_ha, carbon_to_co2e

class ReviewGaps(unittest.TestCase):
    def test_stock_units(self):
        self.assertAlmostEqual(soc_stock_tC_ha(1,1.3,30,0),39)
        self.assertAlmostEqual(soc_stock_tC_ha(1,1.3,30,20),31.2)
        self.assertAlmostEqual(carbon_to_co2e(12),44)
        with self.assertRaises(ValueError): soc_stock_tC_ha(float('nan'),1,30)
    def test_layer_harmonization(self):
        row={**self.row(),'layer_id':'l1','depth_bottom_cm':20,'organic_carbon_pct':1,
             'bulk_density_g_cm3':1.3,'coarse_fragment_volume_pct':0,'bulk_density_basis':'FINE_EARTH_DRY_MASS_PER_FINE_EARTH_VOLUME',
             'depth_reference':'MINERAL_SOIL_SURFACE'}
        self.assertAlmostEqual(profile_stock(pd.DataFrame([row]),20)['soc_tC_ha'],26)
        with self.assertRaises(ValueError): profile_stock(pd.DataFrame([row]),30)
        second={**row,'layer_id':'l2','depth_top_cm':20,'depth_bottom_cm':30}
        self.assertAlmostEqual(profile_stock(pd.DataFrame([row,second]),30)['soc_tC_ha'],39)
    def test_segmentation(self):
        c=counts([1,1,0,0],[1,0,1,0],[1,1,1,0])
        self.assertEqual(c,dict(tp=1,fp=1,fn=1,tn=0))
        self.assertAlmostEqual(metrics(c)['IoU'],1/3)
        self.assertAlmostEqual(metrics(c)['Dice'],.5)
        self.assertIsNone(metrics(dict(tp=0,fp=0,fn=0,tn=4))['IoU'])
    def test_months(self):
        self.assertEqual(len(list(months(date(2024,1,1),date(2025,1,1)))),12)
        a=aggregate([dict(month='2024-01',status='MATCHED',ndvi_mean=.5,vegetation_fraction=.7),dict(month='2024-02',status='NO_USABLE_SCENE')])[0]
        self.assertEqual(a['months_matched'],1); self.assertFalse(a['complete_calendar_year'])
        self.assertEqual(a['median_monthly_ndvi'],.5)
    def row(self):
        return {**dict.fromkeys(FEATURES,.4),'soc_tC_ha':39,'profile_id':'1','latitude':20,'longitude':80,
                'sample_date':'2020-01-10','scene_id':'scene','scene_date':'2020-01-09','source_kind':'MEASURED_LAB',
                'source_reference':'lab record 1','support_type':'POINT','clear_fraction':.8,'satellite_source':'Copernicus Sentinel-2 L2A',
                'target_type':'SOC_STOCK_TC_HA','depth_top_cm':0,'depth_bottom_cm':30,'coordinate_uncertainty_m':10}
    def test_stock_gates(self):
        row=self.row(); self.assertEqual(len(validate_input(pd.DataFrame([row]),'POINT')),1)
        for key,value in [('target_type','SOC_CONCENTRATION_PERCENT_ONLY'),('depth_bottom_cm',20),
                          ('source_kind','SYNTHETIC'),('scene_date','2020-01-10'),('coordinate_uncertainty_m',100)]:
            with self.subTest(key=key),self.assertRaises(ValueError): validate_input(pd.DataFrame([{**row,key:value}]),'POINT')
    def test_neighbor_date_and_self(self):
        row=self.row()
        reference=pd.DataFrame([row,{**row,'profile_id':'2','sample_date':'2020-01-11','soc_tC_ha':99},
                                {**row,'profile_id':'3','sample_date':'2020-01-09','soc_tC_ha':25},
                                {**row,'profile_id':'4','sample_date':'2020-01-10','soc_tC_ha':100}])
        n=neighbor(row,reference); self.assertEqual(n['neighbor_count'],1); self.assertEqual(n['neighbor_soc_mean'],25)
    def test_legacy_blocked_and_area(self):
        a=build_carbon_asset('F1',{'properties':{'area_ha':10}},[],{'baseline_soc_tC_ha':40,'project_soc_tC_ha':42})
        self.assertEqual(a['area_ha'],10); self.assertIsNone(a['project_soc_tC_ha']); self.assertIsNone(a['estimated_removal_tCO2e'])
        self.assertIsNone(a['official_credits'])
        h=a.pop('evidence_sha256'); self.assertEqual(h,digest_json(a))
    def test_point_blocked(self):
        a=build_carbon_asset('F1',{'properties':{'area_ha':10}},[],assessment={'prediction_support':'POINT','project_soc_tC_ha':42})
        self.assertIsNone(a['project_soc_tC_ha'])
    def test_document_gate_and_signed_change(self):
        farm={'properties':{'area_ha':10},'geometry':{'type':'Polygon','coordinates':[[[0,0],[1,0],[1,1],[0,0]]]}}
        obs=[dict(observation_date='2020-01-10',satellite_collection='sentinel-2-l2a',scene_id='s',mean_ndvi=.4)]
        assessment=dict(prediction_support='FIELD',model_target='SOC_Stock_0_30cm_tC_ha',project_soc_tC_ha=38,
              checks=dict(field_support_matches=True,model_outperforms_mean=True,measured_model_available=True))
        with tempfile.TemporaryDirectory() as folder:
            doc=Path(folder)/'lab.txt'; doc.write_text('test fixture only')
            r=dict(farm_id='F1',geometry_sha256=digest_json(farm['geometry']),target='SOC_Stock_0_30cm_tC_ha',
                   sampling_design='REPRESENTATIVE_FIELD_COMPOSITE',stock_basis='FIXED_DEPTH_0_30_CM',soc_tC_ha=40,
                   sample_date='2019-01-01',source_reference='fixture lab',document='lab.txt',document_sha256=hashlib.sha256(doc.read_bytes()).hexdigest())
            a=build_carbon_asset('F1',farm,obs,assessment=assessment,baseline=r,baseline_dir=folder)
            self.assertAlmostEqual(a['estimated_removal_tCO2e'],-73.33333333333333)
            self.assertIsNone(a['conservative_removal_tCO2e']); self.assertIsNone(a['uncertainty_pct'])
            doc.write_text('changed')
            a=build_carbon_asset('F1',farm,obs,assessment=assessment,baseline=r,baseline_dir=folder)
            self.assertIsNone(a['estimated_removal_tCO2e'])

if __name__=='__main__': unittest.main()
