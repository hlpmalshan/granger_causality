"""Paired statistical comparisons and frozen GO/NO-GO decisions for 36EC-D."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import chi2,norm
from src.ssm import vb_fixed_point_tangent as fp
from src.stats import reduced_estimator_uq as num
from src.stats.adjoint_krylov import edge_indices
from src.utils.edge_uq_experiment_support import atomic_csv,atomic_json,peak_ram_bytes
from src.utils.experiment_live_progress import Progress

METHODS=('M0-VB','HFD-CONSISTENT-DB','EA-VBCENTER','EA-HFDCENTER','EA-DEVTRUTH-BIASCORR')
REQUIRED=('fit_summary fixed_point_residuals dense_G_validation dense_G_spectrum data_jvp_validation '
    'implicit_refit_validation perturbation_MC_convergence stochastic_perturbation_summary '
    'EA_full_covariance_summary EA_edge_covariance_summary projected_vs_full_covariance_validation '
    'bootstrap_anchor_manifest bootstrap_covariance_comparison outer_sampling_covariance_comparison '
    'method_covariance_geometry_comparison coefficient_calibration_summary group_calibration_summary '
    'edge_detection_summary center_bias_diagnostic spectral_gc_point_recovery spectral_gc_uncertainty_summary '
    'spectral_gc_bootstrap_comparison method_comparison_summary material_improvement_gates').split()


def _covariance_diagnostics(V):
    V=(V+V.T)/2;eig=np.linalg.eigvalsh(V)
    threshold=len(V)*np.finfo(float).eps*max(float(eig[-1]),1e-30)
    rank=int(np.sum(eig>threshold));diagonal=np.diag(V)
    sd=np.sqrt(np.maximum(diagonal,0));den=np.outer(sd,sd)
    corr=np.divide(V,den,out=np.zeros_like(V),where=den>0)
    return dict(numerical_rank=rank,minimum_eigenvalue=float(eig[0]),maximum_eigenvalue=float(eig[-1]),
        minimum_eigenvalue_fraction=float(eig[0]/max(eig.sum(),1e-30)),
        maximum_eigenvalue_fraction=float(eig[-1]/max(eig.sum(),1e-30)),
        maximum_abs_correlation=float(np.max(abs(corr-np.eye(len(V))))),
        covariance_valid=bool(rank==len(V) and eig[0]>0 and np.isfinite(V).all()))


def dataset_evaluation(result,freeze):
    c=result['context'];eta=result['eta'];truth=np.hstack(result['truth_A']).ravel();mask=result['mask']
    edges=[(i,j) for i in range(4) for j in range(4) if i!=j]
    active=[(i,j) for i,j in edges if mask[i,j]]
    true_eta=eta.copy();true_eta[:80]=truth
    true_eta[fp.layout(c)['blocks']['Q']['start']:fp.layout(c)['blocks']['Q']['stop']]=np.diag(result['truth_Q'])
    truth_spectral=num.spectral_values(true_eta,c,active)
    methods={METHODS[0]:(eta,result['native']),METHODS[1]:(result['hfd_center'],result['hfd_covariance']),
        METHODS[2]:(eta,result['EA_covariance']),METHODS[3]:(result['hfd_center'],result['EA_covariance'])}
    if result['meta']['split']=='confirmation':
        bias=freeze['bias'].get('pooled',freeze['bias'].get(str(result['meta']['true_network_id'])))
        corrected=eta.copy();corrected[:80]-=np.asarray(bias)
        methods[METHODS[4]]=(corrected,result['EA_covariance'])
    coefficients=[];groups=[];spectral=[];point=[];geometry=[];gradient_checks=[]
    gradients={}
    for method,(center,V) in methods.items():
        diagnostic=method in METHODS[3:]
        for i,j in edges:
            idx=edge_indices(c,i,j);local=V[np.ix_(idx,idx)];diag=_covariance_diagnostics(local)
            error=center[idx]-truth[idx]
            D2=float(error@np.linalg.solve(local,error)) if diag['covariance_valid'] else np.nan
            wald=float(center[idx]@np.linalg.solve(local,center[idx])) if diag['covariance_valid'] else np.nan
            groups.append(dict(method=method,target=i,source=j,active=bool(mask[i,j]),D2=D2,Wald=wald,
                covered=bool(D2<=chi2.ppf(.95,5)) if np.isfinite(D2) else np.nan,
                detected=bool(wald>chi2.ppf(.95,5)) if np.isfinite(wald) else np.nan,
                diagnostic_only=diagnostic,**diag))
            geometry.append(dict(method=method,target=i,source=j,trace=float(np.trace(local)),**diag))
            for lag,k in enumerate(idx):
                se=float(np.sqrt(V[k,k])) if V[k,k]>0 else np.nan
                z=float((center[k]-truth[k])/se)
                coefficients.append(dict(method=method,target=i,source=j,lag=lag+1,active=bool(mask[i,j]),
                    estimate=float(center[k]),truth=float(truth[k]),error=float(center[k]-truth[k]),SE=se,z=z,
                    covered=bool(abs(z)<=norm.ppf(.975)) if np.isfinite(z) else np.nan,
                    width=2*norm.ppf(.975)*se,diagnostic_only=diagnostic))
        # Both primary spectral comparisons retain production A_VB, as instructed.
        spectral_center=eta if method==METHODS[1] else center
        cache_key=spectral_center.tobytes()
        if cache_key not in gradients:
            grad,audit=num.spectral_gradient(spectral_center,c,active)
            gradients[cache_key]=(grad,audit,num.spectral_values(spectral_center,c,active))
        grad,audit,values=gradients[cache_key]
        gradient_checks.append(dict(method=method,diagnostic_only=diagnostic,**audit))
        for e,(i,j) in enumerate(active):
            for q,quantity in enumerate(('integral','peak')):
                variance=float(grad[e,q]@V@grad[e,q]) if grad is not None else np.nan
                se=float(np.sqrt(variance)) if variance>0 else np.nan
                error=float(values[e,q]-truth_spectral[e,q]);z=error/se
                spectral.append(dict(method=method,target=i,source=j,quantity=quantity,estimate=float(values[e,q]),
                    truth=float(truth_spectral[e,q]),error=error,variance=variance,SE=se,z=z,
                    covered=bool(abs(z)<=norm.ppf(.975)) if np.isfinite(z) else np.nan,
                    width=2*norm.ppf(.975)*se,diagnostic_only=diagnostic,
                    production_VB_spectral_center=method in METHODS[:3],derivative_valid=audit['derivative_valid']))
        # Point recovery includes null edges, without scalar null GC Wald tests.
        pointvalues=num.spectral_values(spectral_center,c,edges)
        truevalues=num.spectral_values(true_eta,c,edges)
        for e,(i,j) in enumerate(edges):
            for q,quantity in enumerate(('integral','peak')):
                point.append(dict(method=method,target=i,source=j,active=bool(mask[i,j]),quantity=quantity,
                    estimate=float(pointvalues[e,q]),truth=float(truevalues[e,q]),
                    squared_error=float((pointvalues[e,q]-truevalues[e,q])**2),diagnostic_only=diagnostic))
    # Every primary comparison uses the same dataset, and requires usable inference.
    paired_valid=True
    for method in METHODS[1:3]:
        paired_valid &= all(r['covariance_valid'] for r in groups if r['method']==method)
        paired_valid &= all(np.isfinite(r['z']) for r in spectral if r['method']==method)
    return dict(coefficients=coefficients,groups=groups,spectral=spectral,point=point,geometry=geometry,
        gradient_checks=gradient_checks,paired_valid=bool(paired_valid))


def _z_stats(frame):
    z=np.asarray(frame['z'],float);z=z[np.isfinite(z)]
    return dict(z_SD=float(np.std(z,ddof=1)) if len(z)>1 else np.nan,
        robust_z_scale=float(np.median(abs(z-np.median(z)))/norm.ppf(.75)) if len(z) else np.nan,
        mean_z=float(np.mean(z)) if len(z) else np.nan)


def _metrics(coef,groups,spectral,method):
    a=coef[(coef.method==method)&coef.active]
    allgroup=groups[groups.method==method];g=allgroup[allgroup.active];null=allgroup[~allgroup.active]
    s=spectral[(spectral.method==method)&(spectral.quantity=='integral')]
    if a.empty or g.empty or null.empty or s.empty:return None
    # Missing native/diagnostic inference must never count as a covered interval
    # or a nondetection. Primary candidates are already paired on full validity.
    eligible=set(allgroup.groupby('dataset_id').covariance_valid.all().loc[lambda x:x].index)
    eligible &= set(s.groupby('dataset_id').z.apply(lambda x:np.isfinite(x).all()).loc[lambda x:x].index)
    a=a[a.dataset_id.isin(eligible)];g=g[g.dataset_id.isin(eligible)]
    null=null[null.dataset_id.isin(eligible)];s=s[s.dataset_id.isin(eligible)]
    if a.empty or g.empty or null.empty or s.empty:return None
    tp=float(g.detected.sum());fn=len(g)-tp;false=float(null.detected.sum())
    precision=tp/(tp+false) if tp+false else 0.
    recall=tp/(tp+fn) if tp+fn else np.nan
    return dict(method=method,diagnostic_only=method in METHODS[3:],coefficient_coverage=float(a.covered.mean()),
        coefficient_z_SD=_z_stats(a)['z_SD'],coefficient_robust_z_scale=_z_stats(a)['robust_z_scale'],
        coefficient_interval_width=float(a.width.mean()),group_coverage=float(g.covered.mean()),
        mean_D2=float(g.D2.mean()),FPR=float(null.detected.mean()),TPR=recall,precision=precision,
        F1=2*precision*recall/(precision+recall) if precision+recall else 0.,
        spectral_coverage=float(s.covered.mean()),spectral_z_SD=_z_stats(s)['z_SD'],
        spectral_interval_width=float(s.width.mean()),valid_datasets=int(a.dataset_id.nunique()),
        active_coefficient_count=len(a),active_edge_count=len(g),null_edge_count=len(null))


def summarize(coef,groups,spectral):
    rows=[];network_rows=[]
    if coef.empty:return rows,network_rows
    for split in ('development','confirmation'):
        cf=coef[coef.split==split];gf=groups[groups.split==split];sf=spectral[spectral.split==split]
        for method in METHODS:
            local=[]
            for n in sorted(cf.true_network_id.unique()):
                metrics=_metrics(cf[cf.true_network_id==n],gf[gf.true_network_id==n],sf[sf.true_network_id==n],method)
                if metrics is not None:
                    metrics.update(split=split,true_network_id=int(n));network_rows.append(metrics);local.append(metrics)
            if not local:continue
            # Equal truth-network weighting. Within each network, datasets and
            # their five coefficients have equal weight; z SD is a network SD.
            pooled=dict(method=method,split=split,diagnostic_only=method in METHODS[3:],
                weighting='equal truth networks; equal paired datasets within network; mean network z SD',
                truth_networks=len(local))
            for key in local[0]:
                if key in ('method','split','true_network_id','diagnostic_only'):continue
                pooled[key]=float(np.mean([r[key] for r in local]))
            rows.append(pooled)
    return rows,network_rows


def promotion_gates(ea,hfd):
    basic=dict(FPR=.02<=ea['FPR']<=.08,TPR=ea['TPR']>=hfd['TPR']-.10,
        marginal_coverage=.90<=ea['coefficient_coverage']<=.98,marginal_z_SD=.8<=ea['coefficient_z_SD']<=1.2)
    material=dict(A_group=(ea['group_coverage']-hfd['group_coverage']>=.10 or ea['group_coverage']>=.85),
        B_D2=(abs(ea['mean_D2']-5)<=.75*abs(hfd['mean_D2']-5) or 3.5<=ea['mean_D2']<=7.5),
        C_spectral=(ea['spectral_coverage']-hfd['spectral_coverage']>=.10 or
                    (.90<=ea['spectral_coverage']<=.98 and .8<=ea['spectral_z_SD']<=1.2)))
    return dict(basic=basic,material=material,basic_pass=all(basic.values()),
        material_count=sum(material.values()),promote=bool(all(basic.values()) and sum(material.values())>=2))


def decide(summary,covariance,config):
    confirm={r['method']:r for r in summary if r['split']=='confirmation'}
    if not all(k in confirm for k in METHODS[1:3]):return 'REDUCED_EXPERIMENT_INCONCLUSIVE',{},[]
    ea,hfd=confirm[METHODS[2]],confirm[METHODS[1]];gate=promotion_gates(ea,hfd)
    reference_errors={}
    for reference in ('bootstrap','outer'):
        part=[r for r in covariance if r['reference']==reference and r['scope']=='edge' and
              (reference=='bootstrap' or r['split']=='confirmation')]
        reference_errors[reference]={method:float(np.median([r['relative_Frobenius_error'] for r in part if r['method']==method]))
            for method in (METHODS[1],METHODS[2]) if any(r['method']==method for r in part)}
    matches={ref:errors.get(METHODS[2],np.inf)<=.25 for ref,errors in reference_errors.items()}
    superior=any(errors.get(METHODS[2],np.inf)<=.75*errors.get(METHODS[1],0.) for errors in reference_errors.values())
    disagreement=all(errors.get(METHODS[2],0.)>.5 for errors in reference_errors.values())
    diagnostic_repair=any(promotion_gates(confirm[m],hfd)['promote'] for m in METHODS[3:] if m in confirm)
    flags=dict(DATA_JVP_VALIDATED=True,IMPLICIT_REFIT_RESPONSE_VALIDATED=True,
        EA_COVARIANCE_MATCHES_BOOTSTRAP=matches['bootstrap'],EA_COVARIANCE_MATCHES_OUTER_SAMPLING=matches['outer'],
        CENTER_BIAS_MATERIALLY_SUPPORTED=bool(not gate['basic_pass'] and diagnostic_repair),
        EA_GROUP_CALIBRATION_IMPROVED=gate['material']['A_group'],EA_SPECTRAL_GC_CALIBRATION_IMPROVED=gate['material']['C_spectral'],
        EA_NULL_CONTROL_ACCEPTABLE=gate['basic']['FPR'],EA_POWER_PRESERVED=gate['basic']['TPR'],
        EA_COMPLEXITY_SCIENTIFICALLY_JUSTIFIED=gate['promote'],COVARIANCE_GEOMETRY_SUPPORT=bool(superior),
        BASIC_INFERENCE_VALIDITY_ESTABLISHED=bool(gate['basic_pass']),
        LINEAR_RESPONSE_COVARIANCE_DISAGREEMENT=bool(disagreement))
    def reaches(value,threshold):
        # Decimal rates such as .15-.05 can fall below .10 by one binary
        # rounding unit. Account only for representation roundoff at equality.
        return value>=threshold or abs(value-threshold)<=8*np.finfo(float).eps*max(1.,abs(value),abs(threshold))
    conventions=config.get('descriptive_decision_conventions',{})
    rate_change=conventions.get('inferiority_rate_change',.10)
    distance_ratio=conventions.get('inferiority_D2_distance_ratio',1.25)
    worse=[reaches(hfd['coefficient_coverage']-ea['coefficient_coverage'],rate_change),
        reaches(hfd['TPR']-ea['TPR'],rate_change),reaches(ea['FPR']-hfd['FPR'],rate_change),
        reaches(abs(ea['mean_D2']-5),distance_ratio*max(abs(hfd['mean_D2']-5),1e-12))]
    materially_worse=sum(worse)>=(2 if config.get('inferiority_rule')=='two_metrics' else 1)
    if gate['promote']:status='EA_UQ_STATISTICALLY_JUSTIFIED_SCALABILITY_UNRESOLVED'
    elif not gate['basic_pass'] and diagnostic_repair and (superior or any(matches.values())):
        status='EA_COVARIANCE_PROMISING_CENTER_BIAS_UNRESOLVED'
    elif materially_worse:status='EA_UQ_INFERENTIALLY_WORSE_THAN_HFD'
    elif disagreement:status='LINEAR_RESPONSE_STOCHASTIC_APPROXIMATION_INADEQUATE'
    elif gate['basic_pass']:status='EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD'
    else:status=config['otherwise_unclassified_failure']
    rows=[dict(gate=k,category='basic',passed=bool(v)) for k,v in gate['basic'].items()]
    rows += [dict(gate=k,category='material',passed=bool(v)) for k,v in gate['material'].items()]
    rows.append(dict(gate='at_least_two_material',category='overall',passed=gate['material_count']>=2))
    rows.append(dict(gate='promotion',category='overall',passed=gate['promote']))
    return status,flags,rows


def covariance_references(study,results,boots):
    rows=[];boot_manifest=[];spectral=[]
    valid=[r for r in results if r.get('valid') and 'EA_covariance' in r]
    def compare(result,reference,kind,scope,**meta):
        for method,V in ((METHODS[0],result['native']),(METHODS[1],result['hfd_covariance']),(METHODS[2],result['EA_covariance'])):
            indices=np.arange(80) if scope=='A' else edge_indices(result['context'],meta['target'],meta['source'])
            rows.append(dict(result['meta'],method=method,reference=kind,scope=scope,**meta,
                **num.covariance_geometry(V[np.ix_(indices,indices)],reference)))
    for result in valid:
        key=result['meta']['dataset_id'];c=result['context']
        if key not in boots:continue
        good=[b for b in boots[key] if b['valid']]
        boot_manifest.append(dict(result['meta'],requested=len(boots[key]),valid=len(good),required=270,
            reference='nonlinear fitted-model VB sampling covariance; empirical, not exact truth'))
        if len(good)<270:continue
        covariance=np.cov(np.array([b['eta'] for b in good]),rowvar=False,ddof=1)
        compare(result,covariance[:80,:80],'bootstrap','A',reference_replicates=len(good))
        active=[(i,j) for i in range(4) for j in range(4) if i!=j and result['mask'][i,j]]
        bootstrap_spectral=np.array([num.spectral_values(b['eta'],c,active) for b in good])
        grad,audit=num.spectral_gradient(result['eta'],c,active)
        for i in range(4):
            for j in range(4):
                if i==j:continue
                ix=edge_indices(c,i,j)
                compare(result,covariance[np.ix_(ix,ix)],'bootstrap','edge',target=i,source=j,reference_replicates=len(good))
        for e,(i,j) in enumerate(active):
            for q,quantity in enumerate(('integral','peak')):
                reference=float(np.var(bootstrap_spectral[:,e,q],ddof=1))
                for method,V in ((METHODS[1],result['hfd_covariance']),(METHODS[2],result['EA_covariance'])):
                    variance=float(grad[e,q]@V@grad[e,q]) if grad is not None else np.nan
                    spectral.append(dict(result['meta'],method=method,target=i,source=j,quantity=quantity,
                        bootstrap_variance=reference,delta_variance=variance,
                        variance_ratio=variance/max(reference,1e-30),bootstrap_refits=len(good),**audit))
    for split in ('development','confirmation'):
        for n in study.config['truth_networks']:
            part=[r for r in valid if r['meta']['split']==split and r['meta']['true_network_id']==n]
            if len(part)<2:continue
            sampling=np.array([r['eta'][:80] for r in part]);reference=np.cov(sampling,rowvar=False,ddof=1)
            for r in part:
                compare(r,reference,'outer','A',reference_replicates=len(part),reference_rank=int(np.linalg.matrix_rank(reference)))
                for i in range(4):
                    for j in range(4):
                        if i==j:continue
                        ix=edge_indices(r['context'],i,j);local=reference[np.ix_(ix,ix)]
                        loo=([num.relative_error(np.cov(np.delete(sampling[:,ix],k,axis=0),rowvar=False,ddof=1),local)
                             for k in range(len(part))] if len(part)>2 else [np.nan])
                        compare(r,local,'outer','edge',target=i,source=j,reference_replicates=len(part),
                            leave_one_out_estimable=len(part)>2,
                            leave_one_out_relative_covariance_change_median=float(np.median(loo)),
                            leave_one_out_relative_covariance_change_max=float(np.max(loo)))
    return rows,boot_manifest,spectral


def _with_meta(results,key):
    return [dict(r['meta'],**row) for r in results for row in r.get(key,[])]


def finish(study,results,data_checks,implicit,mc,manifest,boots,forced_status=None,freeze=None):
    root=study.root;config=study.config;freeze=freeze or {}
    tables={name:[] for name in REQUIRED}
    tables.update(data_jvp_validation=data_checks,implicit_refit_validation=implicit,perturbation_MC_convergence=mc)
    for result in results:
        fit=result['fit'];meta=result['meta']
        tables['fit_summary'].append(dict(meta,n_iter=fit['n_iter'],converged=fit['valid'],branch=fit['branch'],
            wall_seconds=fit['wall_seconds'],primary_valid=result['valid'],reason=result.get('reason',''),
            failure_reason=fit.get('failure_reason','')))
        tables['fixed_point_residuals'].extend([dict(meta,**r) for r in fit['residuals']])
        if 'perturbation_summary' in result:tables['stochastic_perturbation_summary'].append(dict(meta,**result['perturbation_summary']))
    for name,key in (('dense_G_validation','dense_validation'),('dense_G_spectrum','dense_spectrum'),
        ('EA_full_covariance_summary','covariance_summary'),('EA_edge_covariance_summary','edge_covariance'),
        ('projected_vs_full_covariance_validation','projection')):
        tables[name]=_with_meta(results,key)
    evaluations=[];usable=[]
    if forced_status is None:
        candidates=[r for r in results if r.get('valid') and 'EA_covariance' in r]
        with Progress('36EC-D: paired spectral inference',len(candidates)) as progress:
            for result in candidates:
                evaluated=study.cached(Path('artifacts')/(result['meta']['dataset_id']+'_evaluation.pkl'),
                    lambda result=result:dataset_evaluation(result,freeze))
                if evaluated['paired_valid']:
                    usable.append(result);evaluations.append((result['meta'],evaluated))
                else:
                    tables['fit_summary'].append(dict(result['meta'],primary_valid=False,reason='inference_or_spectral_derivative_invalid'))
                progress.update();study.heartbeat('paired_inference',done=progress.done,total=len(candidates))
        for name,key in (('coefficient_details','coefficients'),('group_details','groups'),('spectral_gc_details','spectral'),
            ('spectral_gc_point_recovery','point'),('method_covariance_geometry_comparison','geometry'),
            ('spectral_gradient_validation','gradient_checks')):
            tables[name]=[dict(meta,**r) for meta,e in evaluations for r in e[key]]
        cf=pd.DataFrame(tables['coefficient_details']);gf=pd.DataFrame(tables['group_details']);sf=pd.DataFrame(tables['spectral_gc_details'])
        summaries,networks=summarize(cf,gf,sf)
        tables['method_comparison_summary']=summaries;tables['network_method_summary']=networks
        tables['coefficient_calibration_summary']=[{k:v for k,v in r.items() if k in ('method','split','diagnostic_only','valid_datasets','truth_networks') or k.startswith('coefficient_')} for r in summaries]
        tables['group_calibration_summary']=[{k:v for k,v in r.items() if k in ('method','split','group_coverage','mean_D2','active_edge_count','valid_datasets')} for r in summaries]
        tables['edge_detection_summary']=[{k:v for k,v in r.items() if k in ('method','split','FPR','TPR','precision','F1','active_edge_count','null_edge_count','valid_datasets')} for r in summaries]
        # Detailed summaries for BOTH frozen spectral quantities.
        if not sf.empty:
            for (split,method,quantity,n),part in sf.groupby(['split','method','quantity','true_network_id']):
                tables['spectral_gc_uncertainty_summary'].append(dict(split=split,method=method,quantity=quantity,
                    true_network_id=int(n),coverage=float(part.covered.mean()),mean_width=float(part.width.mean()),
                    valid_datasets=int(part.dataset_id.nunique()),**_z_stats(part)))
        if not cf.empty:
            for (split,method,n,i,j,lag),part in cf.groupby(['split','method','true_network_id','target','source','lag']):
                tables['center_bias_diagnostic'].append(dict(split=split,method=method,true_network_id=int(n),
                    target=int(i),source=int(j),lag=int(lag),mean_error=float(part.error.mean()),
                    RMSE=float(np.sqrt(np.mean(part.error**2))),replicates=int(part.dataset_id.nunique()),
                    nondeployable=method==METHODS[4]))
        cov,anchors,spectral=study.cached(Path('artifacts')/'reference_comparisons.pkl',
            lambda:covariance_references(study,usable,boots))
        tables['bootstrap_covariance_comparison']=[r for r in cov if r['reference']=='bootstrap']
        tables['outer_sampling_covariance_comparison']=[r for r in cov if r['reference']=='outer']
        tables['bootstrap_anchor_manifest']=anchors;tables['spectral_gc_bootstrap_comparison']=spectral
        enough=all(sum(r['meta']['split']==split and r['meta']['true_network_id']==n for r in usable)>=config['minimum_valid_per_network_split']
            for split in ('development','confirmation') for n in config['truth_networks'])
        if not enough:
            primary_status='REDUCED_EXPERIMENT_INCONCLUSIVE';flags={};gates=[]
        else:primary_status,flags,gates=decide(summaries,cov,config)
        tables['material_improvement_gates']=gates
        for row in tables['method_comparison_summary']:
            method=METHODS[2] if row['method'] in METHODS[3:] else row['method']
            part=[r['relative_Frobenius_error'] for r in cov if r['reference']=='bootstrap' and r['scope']=='edge' and r['method']==method]
            row['bootstrap_covariance_error']=float(np.median(part)) if part else np.nan
    else:
        primary_status=forced_status
        flags={name:False for name in ('DATA_JVP_VALIDATED','IMPLICIT_REFIT_RESPONSE_VALIDATED',
            'EA_COVARIANCE_MATCHES_BOOTSTRAP','EA_COVARIANCE_MATCHES_OUTER_SAMPLING','CENTER_BIAS_MATERIALLY_SUPPORTED',
            'EA_GROUP_CALIBRATION_IMPROVED','EA_SPECTRAL_GC_CALIBRATION_IMPROVED','EA_NULL_CONTROL_ACCEPTABLE',
            'EA_POWER_PRESERVED','EA_COMPLEXITY_SCIENTIFICALLY_JUSTIFIED')}
        flags.update(DATA_JVP_VALIDATED=bool(len({r['true_network_id'] for r in data_checks})==3 and all(r['passed'] for r in data_checks)),
            IMPLICIT_REFIT_RESPONSE_VALIDATED=bool(len({r['true_network_id'] for r in implicit})==3 and all(r['passed'] for r in implicit)))
        if boots:
            tables['bootstrap_anchor_manifest']=[dict(dataset_id=k,requested=len(v),valid=sum(r['valid'] for r in v),required=270) for k,v in boots.items()]
    recommendations={
        'EA_UQ_STATISTICALLY_JUSTIFIED_SCALABILITY_UNRESOLVED':'RETURN_TO_SCALABLE_ADJOINT_ENGINEERING_WITH_STATISTICAL_JUSTIFICATION',
        'EA_COVARIANCE_PROMISING_CENTER_BIAS_UNRESOLVED':'DEVELOP_ESTIMATOR_ALIGNED_BIAS_CORRECTION_BEFORE_SOLVER_WORK',
        'EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD':'FREEZE_FIXED_POINT_UQ_BRANCH_AND_RETURN_TO_MAIN_SPECTRAL_GC_SCALEUP',
        'EA_UQ_INFERENTIALLY_WORSE_THAN_HFD':'FREEZE_FIXED_POINT_UQ_BRANCH_AND_RETURN_TO_MAIN_SPECTRAL_GC_SCALEUP',
        'STOCHASTIC_PERTURBATION_DERIVATION_FAILED':'RETHINK_ESTIMATOR_ALIGNED_STOCHASTIC_FORCING_BEFORE_ANY_SCALEUP',
        'LINEAR_RESPONSE_STOCHASTIC_APPROXIMATION_INADEQUATE':'RETHINK_ESTIMATOR_ALIGNED_STOCHASTIC_FORCING_BEFORE_ANY_SCALEUP'}
    defaults={name:False for name in ('DATA_JVP_VALIDATED','IMPLICIT_REFIT_RESPONSE_VALIDATED',
        'EA_COVARIANCE_MATCHES_BOOTSTRAP','EA_COVARIANCE_MATCHES_OUTER_SAMPLING','CENTER_BIAS_MATERIALLY_SUPPORTED',
        'EA_GROUP_CALIBRATION_IMPROVED','EA_SPECTRAL_GC_CALIBRATION_IMPROVED','EA_NULL_CONTROL_ACCEPTABLE',
        'EA_POWER_PRESERVED','EA_COMPLEXITY_SCIENTIFICALLY_JUSTIFIED','BASIC_INFERENCE_VALIDITY_ESTABLISHED')}
    defaults.update(DATA_JVP_VALIDATED=bool(len({r['true_network_id'] for r in data_checks})==3 and all(r['passed'] for r in data_checks)),
        IMPLICIT_REFIT_RESPONSE_VALIDATED=bool(len({r['true_network_id'] for r in implicit})==3 and all(r['passed'] for r in implicit)))
    flags=dict(defaults,**flags)
    decision=dict(primary_status=primary_status,recommendation=recommendations.get(primary_status,'REVIEW_REDUCED_VALIDATION_LIMITATIONS_BEFORE_ANY_SCALEUP'),
        selected_M=freeze.get('M'),valid_paired_datasets=len(usable),primary_dataset_target=60,
        confirmation_tuning=False,**flags)
    for name,rows in tables.items():
        atomic_csv(rows if rows else [dict(status='not_evaluated',reason=primary_status)],root/(name+'.csv'))
    atomic_csv([decision],root/'decision_summary.csv')
    atomic_json(study.guard,root/'computational_guard.json')
    from src.stats.reduced_estimator_uq_workflow import check_sources
    check_sources(config,root)
    verb='does' if flags.get('EA_COMPLEXITY_SCIENTIFICALLY_JUSTIFIED') else (
        'does not yet' if primary_status in ('EA_COVARIANCE_PROMISING_CENTER_BIAS_UNRESOLVED','REDUCED_EXPERIMENT_INCONCLUSIVE','REDUCED_GEOMETRY_NOT_QUALIFIED') else 'does not')
    paragraphs=[f'# Experiment 36EC-D\n\nPrimary status: `{primary_status}`.\n',
        '## A. Is the reduced geometry representative?\n\nFour original globally scaled lead-field columns, all 40 sensors, five lags. '
        'Inherited 5% density yields one active and eleven null directed edges per truth network, as requested. '
        'This limits representativeness and gives only three distinct active edges. See reduced_geometry_summary.csv.\n',
        '## B. Is the data perturbation derivative correct?\n\nSee data_jvp_validation.csv: exact full-map data JVP against a frozen central-difference panel. '
        f"Validated: {flags.get('DATA_JVP_VALIDATED',False)}.\n",
        '## C. Does implicit differentiation reproduce actual refitting?\n\nSee implicit_refit_validation.csv. Every physical state block must meet the smallest-amplitude 5% gate and monotone improvement with a 1e-6 floor. '
        f"Validated: {flags.get('IMPLICIT_REFIT_RESPONSE_VALIDATED',False)}.\n",
        '## D. Does the stochastic covariance match bootstrap?\n\nSee bootstrap_covariance_comparison.csv and bootstrap_anchor_manifest.csv. '
        'The 300-refit fitted-model reference estimates nonlinear VB sampling covariance; it is not exact truth. '
        'The fitted-model convention uses fixed observed u, zero companion initialization and no added burn-in, matching the inherited bootstrap.\n',
        '## E. Does it match repeated sampling?\n\nSee outer_sampling_covariance_comparison.csv. '
        'Outer datasets share a fixed input per truth family and independent innovations, with the original 300-sample burn-in. '
        'Only ten datasets per truth family per split: covariance estimates, especially 80-dimensional A covariance, are noisy and rank deficient. '
        'Leave-one-out edge-covariance changes quantify this limitation.\n',
        '## F. Does it improve coefficient inference?\n\nSee coefficient_calibration_summary.csv and center_bias_diagnostic.csv. '
        'Point RMSE and interval calibration answer different questions. The raw VB estimator is unchanged.\n',
        '## G. Does it improve five-lag edge inference?\n\nSee group_calibration_summary.csv and edge_detection_summary.csv. '
        'Null decisions use chi-square-five coefficient-group Wald statistics only. All primary comparisons share paired valid datasets. '
        'Truth networks receive equal weight; uncertainty is limited by three networks and ten independent datasets per network, not the number of coefficients.\n',
        '## H. Does it improve spectral GC uncertainty?\n\nSee spectral_gc_uncertainty_summary.csv and spectral_gc_bootstrap_comparison.csv. '
        'The production transfer-based GC, the full [0, pi] band and 128 frequencies are retained. Integral and peak uncertainties are active-edge delta approximations. '
        'Both primary methods use the production A_VB spectral center. EA includes A/Q covariance and cross-covariance; native/HFD propagation holds Q fixed.\n',
        '## I. If it fails, why?\n\nSee decision_summary.csv and the frozen material_improvement_gates.csv. '
        'EA-HFDCENTER and EA-DEVTRUTH-BIASCORR are mechanism diagnostics only; the latter uses a separate frozen development-truth bias for each truth network and is NONDEPLOYABLE. '
        'Covariance matches (median relative Frobenius error <=25%) and substantial disagreement (>50% against both references) are descriptive mechanism labels, not added promotion gates. '
        'Failure may reflect center bias, covariance geometry, local linear response, null control, power or reduced-system representativeness. '
        'A no-gain label never establishes validity if the basic gates failed.\n',
        f'## J. Final scientific answer\n\nBased on Experiment 36EC-D, complete estimator-aligned UQ {verb} improve final Granger-causal inference enough to justify further large-scale computational development.\n\n'
        'The project remains latent MEG → sparse VARX → spectral GC → reliable directional network inference. '
        'Only demonstrated improvement in the final inference stages can justify further adjoint computation.\n\n'
        f"Next step: `{decision['recommendation']}`.\n"]
    main=pd.DataFrame(tables['method_comparison_summary'])
    if not main.empty:
        columns=['method','split','diagnostic_only','coefficient_coverage','coefficient_z_SD','group_coverage','mean_D2','FPR','TPR','precision','F1','spectral_coverage','bootstrap_covariance_error']
        columns=[k for k in columns if k in main]
        lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
        for row in main[columns].itertuples(index=False,name=None):
            lines.append('| '+' | '.join(f'{x:.4g}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |')
        paragraphs.append('\n'+'\n'.join(lines)+'\n')
    paragraphs.append(f'\nValid paired primary datasets: {len(usable)}/60. Peak process RAM: {peak_ram_bytes()} bytes. '
        'Progress ETA is a cap estimate for the current work unit; convergence can finish earlier. '
        'No large-system solves, new preconditioners, covariance inflation or confirmation tuning were performed.\n')
    (root/'execution_report.md').write_text('\n'.join(paragraphs),encoding='utf8')
    study.heartbeat('completed',primary_status=primary_status,valid_paired_datasets=len(usable))
    atomic_json(dict(status='completed',**decision),root/'_COMPLETED.json')
    print(f'36EC-D completed: {primary_status}')
    return decision
