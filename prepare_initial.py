"""NEON DP1.10047.001: inspect and integrate documented soil horizons.
No missing physical measurements are imputed. Stock is calculated, not directly measured.
"""
import argparse, io, json, hashlib, zipfile, re
from pathlib import Path
import pandas as pd
import numpy as np

TABLES=['spc_perplot','spc_perhorizon','spc_bulkdensity','spc_particlesize','spc_biogeochem']
DOI='https://doi.org/10.48443/r517-kg13'

def inputs(path):
    """Read CSVs from directories, NEON zips, and nested monthly zips without extracting."""
    def from_zip(z,prefix,depth=0):
        if depth>3: raise ValueError("Nested archive depth exceeds 3")
        for n in z.namelist():
            if n.lower().endswith('.csv'):
                yield prefix+'!'+n,z.read(n)
            elif n.lower().endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner:
                    yield from from_zip(inner,prefix+'!'+n,depth+1)
    p=Path(path)
    for f in ([p] if p.is_file() else sorted(p.rglob('*'))):
        if f.is_file() and f.suffix.lower()=='.zip':
            with zipfile.ZipFile(f) as z: yield from from_zip(z,f.name)
        elif f.is_file() and f.suffix.lower()=='.csv': yield str(f),f.read_bytes()

def load(path):
    frames={k:[] for k in TABLES}; variables=[]
    for name,b in inputs(path):
        leaf=name.split('!')[-1].split('/')[-1]
        k=next((t for t in TABLES if re.search(r'(^|[._])'+t+r'([._]|$)',leaf)),None)
        if 'variables' in leaf.lower():
            v=pd.read_csv(io.BytesIO(b),dtype=str,low_memory=False)
            v['_source_file']=name; variables.append(v)
        elif k:
            f=pd.read_csv(io.BytesIO(b),dtype=str,low_memory=False)
            f['_source_file']=name; frames[k].append(f)
    missing=[k for k,v in frames.items() if not v]
    if missing: raise ValueError(f"Missing required initial-characterization tables: {missing}. Periodic product is not a substitute.")
    return {k:pd.concat(v,ignore_index=True) for k,v in frames.items()},pd.concat(variables,ignore_index=True) if variables else pd.DataFrame()

def inspect(tables,variables,out):
    out.mkdir(parents=True,exist_ok=True)
    info={k:{'rows':len(v),'columns':list(v.columns),'source_files':int(v._source_file.nunique())} for k,v in tables.items()}
    (out/'schema_report.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    variables.to_csv(out/'variables_reference.csv',index=False)
    print(json.dumps({k:len(v) for k,v in tables.items()},indent=2))

def unique(df,keys,fields):
    # Exact measurement duplicates collapse; conflicting records remain ambiguous.
    cols=list(dict.fromkeys(keys+fields))
    if set(cols)-set(df): raise ValueError(f"Missing configured columns {set(cols)-set(df)}")
    d=df[cols+['_source_file']].copy()
    d=d.dropna(subset=keys)
    d=d[d[keys].apply(lambda x:x.astype(str).str.strip().ne('')).all(axis=1)]
    d=d.drop_duplicates(cols)
    bad=d.duplicated(keys,keep=False)
    return d[~bad].set_index(keys), d[bad][keys].drop_duplicates()

def num(x, name, lo, hi):
    v=float(x)
    if not np.isfinite(v) or not lo<=v<=hi: raise ValueError(f"Invalid {name}: {x}")
    return v

def unit(v,u):
    if u=='percent': return v
    if u=='g/kg': return v/10
    if u=='mg/kg': return v/10000
    raise ValueError('Set carbon_unit to percent, g/kg or mg/kg based on variables_reference.csv')

def mass_to_volume(w,bd,rho):
    # w is mass fraction of 2–20 mm fragments within the <=20 mm material.
    return (w/rho)/(w/rho+(1-w)/bd)

def prep(t,c,out,coarse_path,location_path):
    out.mkdir(parents=True,exist_ok=True)
    if c.get('schema_reviewed') is not True or not c.get('depth_reference') in ('mineral_surface','soil_surface'):
        raise ValueError('Review variables_reference.csv, confirm fields/units and depth reference; set schema_reviewed=true.')
    for k in ('carbon_field','carbon_unit','depth_reference','depth_top','depth_bottom','date_field','bulk_density_field'):
        if not c.get(k): raise ValueError(f"Configure {k}")
    if c['carbon_field'].lower() in ('totalcarbon','carbon','totalc','totalcpercent'):
        raise ValueError('Total carbon is not organic carbon. Select a documented organic-carbon field.')
    if c.get('organic_carbon_definition_confirmed') is not True or c.get('bulk_density_fine_earth_g_cm3_confirmed') is not True:
        raise ValueError('Confirm organic carbon definition and fine-earth bulk density units.')
    # Keep QC strict unless specific nonblank values have been reviewed and allowed.
    def qc(df):
        if 'dataQF' not in df: return df
        return df[df.dataQF.fillna('').astype(str).str.strip().isin(['']+c.get('allowed_dataQF',[]))]
    # Optional automatic fields must be explicitly confirmed against the archive dictionary.
    # Plot centroid coordinates are not accepted as pit coordinates.
    lc=c.get('verified_pit_location_fields') or {}
    cfcol=c.get('verified_total_coarse_volume_field')
    if lc and (c.get('pit_location_definition_confirmed') is not True or set(lc)!={'latitude','longitude','coordinate_uncertainty_m'}):
        raise ValueError('Confirm true pit coordinates and coordinate uncertainty, not plot centroid coordinates.')
    if cfcol and c.get('total_coarse_volume_definition_confirmed') is not True:
        raise ValueError('Confirm field is total >2 mm fragment VOLUME percent, not mass percent or a single size class.')
    plot,bp=unique(qc(t['spc_perplot']),['pitID'],['siteID','plotID',c['date_field']]+list(lc.values()))
    h,bh=unique(qc(t['spc_perhorizon']),['horizonID'],['pitID',c['depth_top'],c['depth_bottom']]+([cfcol] if cfcol else []))
    bd,bb=unique(qc(t['spc_bulkdensity']),['horizonID'],[c['bulk_density_field']])
    chem=t['spc_biogeochem']
    ps=t['spc_particlesize']
    shared=['horizonID','biogeoIDnrcs','biogeoCode']
    if not all(k in chem and k in ps for k in shared):
        # Official spelling can differ in packages; explicit mapping, never fuzzy join.
        shared=['horizonID']+c.get('chemistry_particle_keys',[])
        if len(shared)<3 or not all(k in chem and k in ps for k in shared):
            raise ValueError('Configure chemistry_particle_keys to the two documented shared sample/code fields.')
    chem_u,bc=unique(qc(chem),shared,[c['carbon_field']])
    ps_u,bs=unique(qc(ps),shared,['coarseFrag2To5','coarseFrag5To20'])
    joined=chem_u.reset_index().merge(ps_u.reset_index(),on=shared,suffixes=('_chem','_particle'),validate='one_to_one')
    # Reject conflicting alternate sample IDs rather than selecting arbitrarily.
    n=joined.groupby('horizonID').size()
    joined=joined[joined.horizonID.isin(n[n==1].index)].set_index('horizonID')
    co=pd.read_csv(coarse_path,dtype=str).set_index('horizonID',verify_integrity=True) if coarse_path else pd.DataFrame()
    loc=pd.read_csv(location_path,dtype=str).set_index('pitID',verify_integrity=True) if location_path else pd.DataFrame()
    bad=[]; layers=[]; profiles=[]; candidates=[]
    # Include raw horizon list to avoid accepting missing/QC-excluded depth segments.
    raw=t['spc_perhorizon']
    for pit in sorted(set(raw.pitID.dropna())):
        try:
            pp=plot.loc[pit]
            day=pd.Timestamp(pp[c['date_field']])
            if pd.isna(day): raise ValueError('Missing collection date')
            day=day.strftime('%Y-%m-%d')
            ids=raw.loc[raw.pitID==pit,'horizonID'].dropna().unique()
            if not len(ids): raise ValueError('No horizons')
            staged=[]
            for hid in ids:
                hh=h.loc[hid]
                if hh.pitID!=pit: raise ValueError('Conflicting pit/horizon mapping')
                top=num(hh[c['depth_top']],'top',-200,3000)
                bot=num(hh[c['depth_bottom']],'bottom',-200,3000)
                if bot<=top: raise ValueError('Reversed horizon')
                lo=max(top,0); hi=min(bot,30)
                if hi<=lo: continue
                b=bd.loc[hid]; j=joined.loc[hid]
                density=num(b[c['bulk_density_field']],'bulk density',0.01,3)
                oc=unit(num(j[c['carbon_field']],'organic carbon raw',0,1e6),c['carbon_unit'])
                oc=num(oc,'organic carbon percent',0,100)
                small=num(j.coarseFrag2To5,'coarse 2-5 g/kg',0,1000)
                large=num(j.coarseFrag5To20,'coarse 5-20 g/kg',0,1000)
                w=(small+large)/1000
                if w>=1: raise ValueError('No fine-earth mass or invalid fragment sum')
                if hid in co.index: cf=co.loc[hid]
                elif cfcol: cf={'total_coarse_volume_pct':hh[cfcol],'source_reference':str(hh['_source_file'])+'; '+cfcol+'; '+str(hid)}
                else: raise ValueError(f'{hid}: missing documented coarse fragment volume or >20 mm evidence')
                ref=str(cf.get('source_reference','')).strip()
                if not ref or ref.lower()=='nan': raise ValueError('Missing coarse fragment provenance')
                if pd.notna(cf.get('total_coarse_volume_pct')) and str(cf.get('total_coarse_volume_pct')).strip():
                    vol=num(cf.total_coarse_volume_pct,'total >2 mm volume percent',0,99.999)/100
                    method='DOCUMENTED_TOTAL_VOLUME'
                else:
                    # This is an explicit derived estimate, not a directly measured total volume.
                    v20=num(cf.get('gt20_volume_pct'),'documented >20 mm volume percent',0,99.999)/100
                    rho=num(cf.get('rock_density_g_cm3'),'rock density assumption',0.5,5)
                    vol=v20+(1-v20)*mass_to_volume(w,density,rho)
                    method='MASS_TO_VOLUME_ESTIMATE'
                stock=oc*density*(hi-lo)*(1-vol)
                staged.append(dict(profile_id=pit,horizonID=hid,siteID=pp.siteID,plotID=pp.plotID,sample_date=day,
                    top_cm=lo,bottom_cm=hi,organic_carbon_pct=oc,bulk_density_g_cm3=density,
                    coarse_2_20_mass_g_kg=small+large,coarse_volume_pct=vol*100,coarse_method=method,
                    layer_soc_tC_ha=stock,coarse_reference=ref,chemistry_file=j['_source_file_chem'],
                    particlesize_file=j['_source_file_particle'],bulk_density_file=b['_source_file'],horizon_file=hh['_source_file'],
                    source_reference=DOI+'; '+str(hid)))
            staged.sort(key=lambda z:z['top_cm'])
            last=0
            for layer in staged:
                if abs(layer['top_cm']-last)>1e-6: raise ValueError('Gap or overlap in 0–30 cm')
                last=layer['bottom_cm']
            if last!=30: raise ValueError('Incomplete 0–30 cm profile')
            estimated=any(z['coarse_method']!='DOCUMENTED_TOTAL_VOLUME' for z in staged)
            r=dict(profile_id=pit,siteID=pp.siteID,plotID=pp.plotID,sample_date=day,depth_top_cm=0,depth_bottom_cm=30,
                depth_reference=c['depth_reference'],soc_tC_ha=sum(z['layer_soc_tC_ha'] for z in staged),
                target_type='SOC_STOCK_TC_HA',support_type='POINT',source_kind='NEON_DERIVED_STOCK' if estimated else 'MEASURED_LAB',
                stock_quality='DERIVED_FRAGMENT_VOLUME' if estimated else 'DOCUMENTED_FRAGMENT_VOLUME',
                source_reference=DOI+'; '+str(pit),plot_source_file=pp['_source_file'])
            # Only independently confirmed pit-level coordinates are eligible for satellite fusion.
            try:
                if pit in loc.index: ll=loc.loc[pit]
                elif lc: ll=pd.Series({**{k:pp[v] for k,v in lc.items()},'source_reference':str(pp['_source_file'])+'; '+str(pit)})
                else: raise ValueError('Missing documented pit coordinates')
                r.update(latitude=num(ll.latitude,'latitude',-80,84),longitude=num(ll.longitude,'longitude',-180,180),
                         coordinate_uncertainty_m=num(ll.coordinate_uncertainty_m,'coordinate uncertainty',0,30),
                         coordinate_reference=str(ll.source_reference))
                if not r['coordinate_reference'].strip() or r['coordinate_reference'].lower()=='nan': raise ValueError('Missing location provenance')
                if day<'2017-04-01': raise ValueError('Before matching cutoff')
                if estimated: raise ValueError('Derived volume: separate sensitivity study only')
                candidates.append(r.copy())
                r['satellite_eligibility']='ELIGIBLE'
            except Exception as e:
                r['satellite_eligibility']=str(e)
            profiles.append(r); layers.extend(staged)
        except Exception as e: bad.append({'pitID':pit,'reason':str(e)})
    pd.DataFrame(layers).to_csv(out/'stock_layers.csv',index=False)
    pd.DataFrame(profiles).to_csv(out/'stock_profiles.csv',index=False)
    pd.DataFrame(candidates,columns=['profile_id','siteID','plotID','sample_date','depth_top_cm','depth_bottom_cm','depth_reference','soc_tC_ha','target_type','support_type','source_kind','stock_quality','source_reference','plot_source_file','latitude','longitude','coordinate_uncertainty_m','coordinate_reference']).to_csv(out/'stock_satellite_candidates.csv',index=False)
    pd.DataFrame(bad,columns=['pitID','reason']).to_csv(out/'rejected_profiles.csv',index=False)
    summary={'pits':int(raw.pitID.nunique()),'complete_stock_profiles':len(profiles),'satellite_candidates':len(candidates),
             'rejected':len(bad),'ambiguous_table_keys':dict(plot=len(bp),horizon=len(bh),bulk_density=len(bb),chemistry=len(bc),particle_size=len(bs)),
             'source':DOI,'config':c}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('archive',type=Path); a.add_argument('--out',type=Path,default=Path('outputs/initial'))
    a.add_argument('--config',type=Path); a.add_argument('--coarse',type=Path); a.add_argument('--locations',type=Path)
    args=a.parse_args(); t,v=load(args.archive); inspect(t,v,args.out)
    if args.config: prep(t,json.loads(args.config.read_text()),args.out,args.coarse,args.locations)
    else: print('Inspection only. Review schema and supply --config, --coarse, --locations.')
