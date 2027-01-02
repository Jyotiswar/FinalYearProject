from greenledger_asset.asset import build_carbon_asset

def test_legacy_demo_not_used():
    a=build_carbon_asset('F1', {'properties':{'area_ha':10}}, [], {'baseline_soc_tC_ha':40,'project_soc_tC_ha':42})
    assert a['area_ha']==10
    assert a['soc_change_tC_ha'] is None
    assert a['estimated_removal_tCO2e'] is None
    assert a['official_credits'] is None
