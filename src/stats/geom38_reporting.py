"""Gate-aware mechanism summaries; unavailable evidence never becomes zero."""
import json
from pathlib import Path
import numpy as np
from src.stats.geom38_support import panel,name,unit,atomic_json,atomic_csv
from src.ssm.geom38_map import Layout,NAMES
from src.stats.geom38_numerics import energies,overlap

TABLES=('acceleration_trace','acceleration_summary','reference_stationarity','jvp_validation',
    'dominant_eigenvalues','slow_mode_block_energy','slow_mode_profile_overlap','alpha_map_derivative',
    'implicit_profile_response','implicit_solver_diagnostics','observed_profile_curvature','complete_profile_curvature',
    'profile_information_retention','nested_nuisance_profile_information','information_collapse_summary','basin_diagnostics','geometry_status')


def gather(root,digest):
    root=Path(root);tables={key:[] for key in TABLES};refs={};geos={};profiles={}
    tables['complete_profile_curvature']=unit(root,digest,'COMPLETE_LOCAL') or []
    for item in panel():
        key=name(item);ref=unit(root,digest,'ACC_'+key)
        if ref:
            refs[key]=ref;tables['acceleration_summary'].append(ref['summary'])
            tables['acceleration_trace'].extend(dict(item,**r) for r in ref['state'].history_)
            tables['reference_stationarity'].extend(dict(item,**r,stationary=ref['summary']['stationary']) for r in ref['state'].verified)
        for label in ('FINAL','1600'):
            geo=unit(root,digest,'GEOM_'+label+'_'+key)
            if not geo:continue
            geos[(key,label)]=geo;meta=dict(item,reference_label=label,stationary_reference=geo['stationary'])
            eig=geo.get('eigen')
            tables['geometry_status'].append(dict(meta,jvp_validated=geo['jvp_validated'],reason=geo.get('reason'),
                krylov_status=eig['status'] if eig else 'NOT_RUN',products=eig['products'] if eig else 0,
                spectrum_complete=eig['complete'] if eig else False,
                nonnormal_transient='UNASSESSED_WITHOUT_TRANSPOSE',left_modes='NO_CURRENT_L3_VJP'))
            tables['jvp_validation'].extend(dict(meta,**r) for r in geo['validation'])
            if geo.get('eigen'):
                tables['dominant_eigenvalues'].extend(dict(meta,**r,spectrum_complete=geo['eigen']['complete'],krylov_status=geo['eigen']['status']) for r in geo['eigen']['rows'])
                tables['slow_mode_block_energy'].extend(dict(meta,**r) for r in geo['energy'])
        profile=unit(root,digest,'PROFILE_'+key)
        if not profile:continue
        profiles[key]=profile
        for dest,source in [('alpha_map_derivative','alpha_derivative'),('implicit_solver_diagnostics','solvers'),('jvp_validation','restricted_validation'),('slow_mode_profile_overlap','overlaps')]:
            tables[dest].extend(dict(item,**r) for r in profile[source])
        ic=profile['complete_curvature']['curvature']
        for level in profile['levels']:
            tables['observed_profile_curvature'].extend(dict(item,**r,reliable=level['reliable'],reason=level['reason']) for r in level['rows'])
            tables['nested_nuisance_profile_information'].append(dict(item,level=level['level'],nuisance_set=level['name'],
                curvature=level.get('estimate'),reliable=level['reliable'],reason=level['reason']))
            if level.get('response') is not None:
                tables['implicit_profile_response'].extend(dict(item,level=level['level'],coordinate=i,response=float(v)) for i,v in enumerate(level['response']))
        full=profile['levels'][-1];reliable=full['reliable'] and ic>0
        tables['profile_information_retention'].append(dict(item,observed_curvature=full.get('estimate'),complete_curvature=ic,
            ratio=full['estimate']/ic if reliable else None,reliable=reliable))
        for left,right,label in zip(profile['levels'],profile['levels'][1:],('same-target recurrent compensation','TRF compensation','Q compensation','network-wide recurrent compensation','remaining B/Q compensation')):
            reliable=left['reliable'] and right['reliable']
            tables['information_collapse_summary'].append(dict(item,transition=f"N{left['level']}_N{right['level']}",
                interpretation=label,information_loss=left['estimate']-right['estimate'] if reliable else None,reliable=reliable))
    for alpha in (0.,1.):
        pair=[r for r in refs.values() if r['item']['alpha']==alpha]
        stationary=[r for r in pair if r['summary']['stationary']]
        bystart={r['item']['start_label']:r for r in stationary};both=len(bystart)==2
        gap=bystart['S2_TRUTH']['summary']['observed_loglik']-bystart['S0_IND']['summary']['observed_loglik'] if both else None
        tables['basin_diagnostics'].append(dict(alpha=alpha,both_stationary=both,stationary_start_gap=gap,
            distinct_basins=bool(both and abs(gap)>2),best_stationary_loglik=max(r['summary']['observed_loglik'] for r in stationary) if stationary else None,
            starts_stationary=len(stationary),global_optimum_claimed=False))
    # Endpoint displacement and 1600/final slow-mode comparisons are descriptive
    # and use scaled physical nuisance coordinates at the stated reference.
    prim=[refs.get(name(item)) for item in panel() if item['start_label']=='S2_TRUTH']
    if all(prim) and all(r['summary']['stationary'] for r in prim):
        layout=Layout(prim[0]['param'],15,0);difference=layout.pack(prim[1]['param'])-layout.pack(prim[0]['param'])
        for ref in prim:
            key=name(ref['item']);geo=geos.get((key,'FINAL'))
            if not geo or not geo.get('eigen') or not geo['eigen']['complete']:continue
            displacement=difference/geo['scales']
            for i,v in enumerate(geo['eigen']['vectors'].T):
                tables['slow_mode_profile_overlap'].append(dict(ref['item'],mode=i,overlap=overlap(v,displacement),
                    direction='ENDPOINT_DISPLACEMENT',near_unit=abs(geo['eigen']['values'][i])>=.99,**energies(displacement,layout)))
    comparisons=[]
    for item in panel()[:2]:
        a,b=geos.get((name(item),'1600')),geos.get((name(item),'FINAL'))
        if a and b and a.get('eigen') and b.get('eigen') and a['eigen']['complete'] and b['eigen']['complete']:
            # Compare in the final scaled coordinates, not two incompatible bases.
            v=a['eigen']['vectors'][:,0]*a['scales']/b['scales'];w=b['eigen']['vectors'][:,0]
            comparisons.append(dict(item,rho_1600=a['eigen']['estimated_spectral_radius'],rho_final=b['eigen']['estimated_spectral_radius'],
                dominant_subspace_overlap=overlap(w,v.real) if abs(a['eigen']['values'][0].imag)<1e-8 else None,provisional=True))
    return tables,refs,geos,profiles,comparisons


def decide(cfg,tables,refs,geos,profiles,complete):
    primary=[refs.get(name(item)) for item in panel()[:2]]
    stationary=all(primary) and all(r['summary']['stationary'] for r in primary)
    geometry=[geos.get((name(item),'FINAL')) for item in panel()[:2]]
    jvp=all(geometry) and all(g['jvp_validated'] for g in geometry)
    spectra=jvp and all(g.get('eigen') and g['eigen']['complete'] for g in geometry)
    retention=tables['profile_information_retention'];reliable=len(retention)==2 and all(r['reliable'] for r in retention)
    near=bool(spectra and all(g['eigen']['estimated_spectral_radius']>=.99 for g in geometry))
    ratio_small=bool(reliable and all(r['ratio']<.10 for r in retention));ratio_large=bool(reliable and all(r['ratio']>=.30 for r in retention))
    strong=bool(reliable and all(r['complete_curvature']>cfg['strong_complete_curvature_min'] for r in retention))
    aligned=bool(len(profiles)==2 and all(any(o['near_unit'] and o['overlap']>=.5 for o in p['overlaps']) for p in profiles.values()))
    endpoints=tables['basin_diagnostics'];valid_end=all(r['best_stationary_loglik'] is not None for r in endpoints)
    delta=endpoints[1]['best_stationary_loglik']-endpoints[0]['best_stationary_loglik'] if valid_end else None
    preference='UNRESOLVED' if delta is None else ('TRUTH' if delta>2 else ('ATTENUATION' if delta < -2 else 'EQUIVALENT'))
    basins=any(r['distinct_basins'] for r in endpoints)
    mechanism='INCONCLUSIVE';next_step='COMPLETE_38P_GATED_DIAGNOSTICS'
    if complete:
        if not stationary:mechanism='ACCELERATION_REFERENCE_INVALID';next_step='REFERENCE_STATIONARITY_DIAGNOSTIC'
        elif not jvp:mechanism='JVP_INVALID';next_step='CURRENT_L3_DERIVATIVE_REPAIR'
        elif basins:mechanism='MULTIPLE_LIKELIHOOD_BASINS_PRIMARY';next_step='INITIALIZATION_AND_CONTINUATION_GEOMETRY'
        elif strong and ratio_small and near and aligned and preference=='EQUIVALENT':
            mechanism='MIXED_MECHANISM';next_step='RESOLVE_CURRENT_MAP_OBJECTIVE_ALIGNMENT'
            if cfg['identity_applicability']=='EXACT_IDENTITY_JUSTIFIED':
                mechanism='MISSING_INFORMATION_WEAK_IDENTIFIABILITY';next_step='STRUCTURAL_INFORMATION_RESCUE'
        elif reliable and ratio_large and near and preference=='TRUTH':
            mechanism='OPTIMIZATION_PRIMARY_WITH_IDENTIFIABLE_PROFILE';next_step='PROSPECTIVE_FULL_MAP_ACCELERATED_EM_VALIDATION'
        elif strong and ratio_small and spectra and not aligned:
            mechanism='WEAK_IDENTIFIABILITY_WITHOUT_SLOW_MODE_ALIGNMENT';next_step='STRUCTURAL_INFORMATION_RESCUE'
        elif ratio_large and near:mechanism='EM_SLOW_MODE_WITHOUT_MAJOR_INFORMATION_LOSS';next_step='CURRENT_L3_SLOW_MODE_DIAGNOSTIC'
        elif reliable:mechanism='MIXED_MECHANISM';next_step='RESOLVE_LOCAL_INFORMATION_AND_BASIN_GEOMETRY'
        else:next_step='RESOLVE_PROFILE_SENSITIVITY_RELIABILITY'
    return dict(primary_mechanism=mechanism,NEXT_EXPERIMENT=next_step,primary_references_stationary=bool(stationary),
        JVP_VALIDATED=bool(jvp),spectral_analysis_reliable=bool(spectra),profile_information_reliable=bool(reliable),
        STRONG_INFORMATION_LOSS=ratio_small,NEAR_UNIT_EM_MODE=near,SLOW_MODE_PROFILE_ALIGNED=aligned,
        EXTREME_NEAR_UNIT_EM_MODE=bool(spectra and all(g['eigen']['estimated_spectral_radius']>=.999 for g in geometry)),
        observed_edge_preference=preference,delta_L3=delta,stationary_multiple_basins=basins,
        missing_information_identity=cfg['identity_applicability'],consistent_with_missing_information_theory='QUALITATIVE_PATTERN_ONLY' if strong and ratio_small and near and aligned else 'NOT_ESTABLISHED',
        MISSING_INFORMATION_INTERPRETATION_SUPPORTED=mechanism=='MISSING_INFORMATION_WEAK_IDENTIFIABILITY',
        ACCELERATION_IS_STATISTICAL_REMEDY=False,T_SENSITIVITY_GATE_OPEN=mechanism in ('MISSING_INFORMATION_WEAK_IDENTIFIABILITY','WEAK_IDENTIFIABILITY_WITHOUT_SLOW_MODE_ALIGNMENT'),
        complete=complete,one_edge_only=True)


def save(root,cfg,digest,status,reason=None,plots=True):
    root=Path(root);tables,refs,geos,profiles,comparisons=gather(root,digest)
    decision=decide(cfg,tables,refs,geos,profiles,status=='COMPLETED');decision.update(execution_status=status,reason=reason)
    for key,rows in tables.items():atomic_csv(rows,root/(key+'.csv'))
    atomic_csv(comparisons,root/'local_map_state_comparison.csv')
    checks=[dict(p['item'],**r) for p in profiles.values() for level in p['levels'] for r in level['checks']]
    atomic_csv(checks,root/'profile_reoptimization_checks.csv')
    atomic_csv([decision],root/'decision_summary.csv');atomic_json(decision,root/'decision_details.json')
    clocks=[dict(work_unit=p.name[:-11],**json.loads(p.read_text())) for p in (root/'logs').glob('*_clock.json')]
    atomic_csv(clocks,root/'runtime_summary.csv')
    report(root,decision,tables,refs,geos,profiles,cfg)
    if plots:
        from src.stats.geom38_figures import render
        render(root,tables,decision,profiles)
    return decision


def report(root,d,tables,refs,geos,profiles,cfg):
    compact=lambda rows:json.dumps(rows,default=lambda x:float(x) if np.isscalar(x) else str(x))
    refrows=tables['acceleration_summary'];eigen=[r for r in tables['dominant_eigenvalues'] if r['mode']==0]
    curves=tables['nested_nuisance_profile_information'];collapse=tables['information_collapse_summary']
    answers=[
        'All four states are validated in historical_state_validation.csv; A/Theta/physical B/Q, identity, fixed edge, stability and recomputed likelihood are checked against exact saved states.',
        compact([{k:r[k] for k in ('alpha','start_label','stationary','status')} for r in refrows]),
        compact([{k:r[k] for k in ('alpha','start_label','ordinary_map_evaluations','smoother_calls','accelerated_proposals','charged_evaluations')} for r in refrows]),
        'REFERENCE_STATIONARY requires five consecutive ordinary sweeps passing the physical fixed-point, A/B/Q and likelihood gates. '+str(d['primary_references_stationary']),
        'The full ordinary map and objective are preserved. Equality to the infinite ordinary-EM basin is unassessed; stationary current-map verification is distinct from that claim.',
        compact(tables['basin_diagnostics']),
        'Current constrained-L3 analytic JVP validated: '+str(d['JVP_VALIDATED'])+'. See all random/block directions and epsilon errors; restricted conditional-map validation is included.',
        compact([r for r in eigen if r['alpha']==0]),compact([r for r in eigen if r['alpha']==1]),
        'Near unit means magnitude>=.99; extreme means>=.999. '+str(d['NEAR_UNIT_EM_MODE'])+'. Partial Arnoldi spectra are not treated as the dominant spectrum.',
        compact([r for r in tables['slow_mode_block_energy'] if r['mode']==0]),
        'The five energies use scaled physical coordinates and exclude the tested edge. They sum to one for nonzero modes. See the preceding decomposition.',
        'Coordinate-wise physical responses are in implicit_profile_response.csv. Failed GMRES solves are unassessed, not regularized into a solution.',
        compact([dict(p['item'],energy=p['levels'][-1].get('energy')) for p in profiles.values()]),
        compact(tables['slow_mode_profile_overlap']),compact(tables['complete_profile_curvature']),
        compact([r for r in curves if r['level']==5]),compact(tables['profile_information_retention']),
        compact([r for r in collapse if r['transition']=='N0_N1']),compact([r for r in collapse if r['transition']=='N1_N2']),
        compact([r for r in collapse if r['transition']=='N2_N3']),compact([r for r in collapse if r['transition']=='N3_N4']),
        compact([r for r in curves if r['level']==5])+'. Strong loss threshold: reliable retention<.10.',
        cfg['identity_applicability']+': '+cfg['identity_reason']+' Local fixed-point geometry can provide qualitative consistency, never an exact information identity here.',
        d['primary_mechanism']+'. One synthetic edge cannot establish structural non-identifiability.',
        'Acceleration is a reference-acquisition tool. It is not a statistical remedy, and no production estimator is replaced. Speedup is unassessed without a stationary ordinary comparator.',
        d['observed_edge_preference']+'; best stationary frozen-start delta='+str(d['delta_L3'])+'. No global maximum is claimed.',
        '38L misalignment is qualified by current reference, basin, derivative and profile reliability. Unconverged endpoints cannot settle it. '+d['primary_mechanism'],
        str(d['NEXT_EXPERIMENT']=='STRUCTURAL_INFORMATION_RESCUE')+'. Future work only.',
        str(d['NEXT_EXPERIMENT']=='PROSPECTIVE_FULL_MAP_ACCELERATED_EM_VALIDATION')+'. Future work only.',
        str(d['T_SENSITIVITY_GATE_OPEN'])+'. No sample-length experiment is run in38P.',d['NEXT_EXPERIMENT']+'.'
    ]
    text='# Experiment 38P — EM geometry of one missed edge\n\nExecution status: '+d['execution_status']+'\n\n'
    text+='\n\n'.join(f'{i}. {a}' for i,a in enumerate(answers,1))
    text+='\n\nExact-identity theory: [Dempster, Laird & Rubin (1977)](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x), [Meng & Rubin (1991)](https://doi.org/10.1080/01621459.1991.10475130). Applicability is restricted by the repository-specific initial-state and numerical conventions above.\n'
    pending=root/'scientific_report.md.pending';pending.write_text(text,encoding='utf8');pending.replace(root/'scientific_report.md')


def console(root,result):
    import pandas as pd
    print('EXPERIMENT 38P COMPLETE' if result['complete'] else 'EXPERIMENT 38P: '+result['execution_status'])
    for label,file in [('REFERENCE STATES / ACCELERATION','acceleration_summary'),('EM GEOMETRY','dominant_eigenvalues'),
        ('PROFILE INFORMATION','nested_nuisance_profile_information'),('PROFILE_INFORMATION_RETENTION','profile_information_retention'),
        ('INFORMATION COLLAPSE','information_collapse_summary'),('BASINS','basin_diagnostics')]:
        print(label+'\n'+pd.read_csv(Path(root)/(file+'.csv')).to_string(index=False))
    for key in ('observed_edge_preference','delta_L3','primary_mechanism','MISSING_INFORMATION_INTERPRETATION_SUPPORTED','ACCELERATION_IS_STATISTICAL_REMEDY','NEXT_EXPERIMENT'):
        print(key.upper()+': '+str(result[key]))
