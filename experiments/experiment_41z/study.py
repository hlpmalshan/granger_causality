"""Reused transition moments, learned controls, and structural interventions."""
from time import perf_counter

import numpy as np

from experiments.experiment_41y import panel, study as y
from experiments.experiment_41y.__main__ import ROOT as YROOT
from src.stats import adaptive_subspace41z as z, fusion_risk41y as risk
from src.utils.qshrink38_io import unit

x,w,r,d,qrun=y.x,y.w,y.r,y.d,y.qrun
REFERENCES=('BASE',x.POST,'DYNAMIC-SUBSPACE-CHANGE-AWARE','PROJECTED-41W-CHANGE-AWARE','SCORE-FUSE-SUPPORT-GATED',
            'PROJECTED-BIAS-AWARE-RELIABILITY','PROJECTED-PIECEWISE','PROJECTED-SPECTRAL-RISK','PROJECTED-COEFFICIENT-SPECTRAL')
TRANSITION={'TRANSITION-RISK-RELIABILITY':'linear_combined','TRANSITION-RISK-PIECEWISE':'piecewise_correction',
            'TRANSITION-SPECTRAL-RISK':'linear_spectral','TRANSITION-COEFFICIENT-SPECTRAL':'linear_composite',
            'TRANSITION-LOCAL-POOLED':'linear_combined','TRANSITION-LOCAL-ONLY':'linear_combined'}
DIRECTIONS={'RADIAL-ONLY':(0,False,.0),'DIRECTION-ONLY':(1,True,.10),'RADIAL-DIRECTION-1':(1,False,.10),
            'RADIAL-DIRECTION-2':(2,False,.10),'POST-DIRECTION':(1,False,0.),'FUSED-DIRECTION':(1,False,.20),
            'SPECTRAL-DIRECTION':(1,False,.10),'FULL-GROUP-REFINEMENT':(4,False,.10)}
SUPPORT=('SUPPORT-ONLY','SUPPORT-ROW-LOCAL','SUPPORT-SHRINK','SUPPORT-HARD','SUPPORT-INCOMING-EXISTING','SUPPORT-INCOMING-POST')
INTEGRATED=('SUPPORT-AMPLITUDE','AMPLITUDE-DIRECTION','SUPPORT-DIRECTION','FULL-ADAPTIVE-SUBSPACE','FULL-ADAPTIVE-SPECTRAL')


def conditional_target(meta):
    return (meta['scenario'],meta['window_end']) in (('N0',6000),('N2-04',6000),('N2-08',6000),('N2-08',11000))


def read(root,config,meta,suffix):
    parent=YROOT if meta['partition']!='CONFIRMATION' else root
    token=qrun.token(meta)
    digest=config['ref_y'] if parent==YROOT else config['run_digest']
    return r.s.j.i41.required(parent,digest,token+suffix)


def cases(root,digest,config,bundle):
    meta=bundle['c']['meta']
    token=qrun.token(meta)
    if meta['partition']!='CONFIRMATION' and (YROOT/'artifacts'/f'{token}_noise_32.pkl').exists():
        return [read(root,config,meta,f'_projected_{i:02d}') for i in range(32)]
    return panel.conditional(root,digest,config,bundle,32)


def sensitivity(root,digest,config,bundle):
    meta=bundle['c']['meta']
    if meta['partition']!='CONFIRMATION' and (YROOT/'artifacts'/f'{qrun.token(meta)}_spectral.pkl').exists():
        return read(root,config,meta,'_spectral')
    return y.spectral(root,digest,config,bundle)


def transition(root,digest,config,bundle,case,models,trained,include_references=True,spectral=None):
    spectral=spectral or sensitivity(root,digest,config,bundle)
    result=[]
    if include_references:
        old={name:(models[key],kind,guard) for name,(key,kind,guard) in y.LEARNED.items() if name in REFERENCES}
        methods=[*REFERENCES,x.GLS]
        result.append(y.evaluate(config,bundle,case,methods,old,spectral))
    for name,key in TRANSITION.items():
        current=case
        if name.endswith(('LOCAL-POOLED','LOCAL-ONLY')):
            projected={}
            for target,row in case['projected'].items():
                local=row['O']
                memory,ess=row['pools']['PROJECTED-41W-CHANGE-AWARE']
                compat=row['temporal'][-1][2] if row['temporal'] else 1.
                kappa=0. if name.endswith('LOCAL-ONLY') else float(compat*np.median(row['compatibility']))
                projected[target]=dict(row,pools=dict(row['pools'],**{'PROJECTED-41W-CHANGE-AWARE':(
                    (1-kappa)*local+kappa*memory,1./((1-kappa)**2/995+kappa**2/ess))}))
            current=dict(case,projected=projected)
        result.append(y.evaluate(config,bundle,current,[name],{name:(trained[key],'SCORE-FUSE-FIXED',True)},spectral))
    result.append(y.evaluate(config,bundle,case,['NO-ADDITIONAL-CORRECTION']))
    return {key:({k:v for item in result for k,v in item[key].items()} if key=='arrays' else
                 [row for item in result for row in item[key]]) for key in result[0]}


def replay(root,config,meta,models):
    b=read(root,config,meta,'_summary')
    source='_validation_evaluation' if meta['partition']=='VALIDATION' else '_replication_evaluation'
    old=read(root,config,meta,source)['nominal']
    names=[name for name in REFERENCES if name in old['arrays']]
    learned={name:(models[key],kind,guard) for name,(key,kind,guard) in y.LEARNED.items() if name in names}
    spectral=read(root,config,meta,'_spectral') if learned else None
    fresh=y.evaluate(config,b,b,names,learned,spectral)
    expected={row['method']:row for row in old['recovery']}
    checks=[]
    for name,A in fresh['arrays'].items():
        x.s.check(checks,name+' coefficient replay',A,old['arrays'][name],atol=1e-10)
    for row in fresh['recovery']:
        for field in ('RelErr_A','GC_NRMSE','GC_AUPRC','GC_RMSE_high'):
            x.s.check(checks,row['method']+' '+field,row[field],expected[row['method']][field],atol=1e-10)
    return [dict(meta,**entry) for entry in checks]


def oracle(config,bundle,A,reference):
    c=bundle['c']; truth=c['data']['truth']['A']; off=d.q.OFF
    rows=[dict(row,reference=reference,Q_reference='ARCHIVED') for row in y.component_oracles(config,bundle,A)]
    active=(np.linalg.norm(truth,axis=0)>0)&c['protected']
    protected=A.copy(); protected[:,active]=truth[:,active]
    all_cross=A.copy(); all_cross[:,off]=truth[:,off]
    tests={'ORACLE-TRUE-PROTECTED-COEFFICIENTS':(protected,False),
           'ORACLE-ALL-CROSS':(all_cross,False),'ORACLE-ALL-CROSS-SELF':(truth,False),
           'ORACLE-ALL-CROSS-Q':(all_cross,True),'ORACLE-ALL-A-Q':(truth,True)}
    for name,(arr,use_q) in tests.items():
        model=c
        if use_q:
            model=dict(c,data=dict(c['data'],param=dict(c['data']['param'],Q=c['data']['truth']['Q'])))
        radius=d.q.var_companion_spectral_radius(arr)
        row=dict(c['meta'],method=name,reference=reference,Q_reference='TRUE' if use_q else 'ARCHIVED',
                 raw_spectral_radius=radius)
        if radius>=d.q.RADIUS:
            row['status']='UNSTABLE_RAW_ORACLE'
        else:
            metrics,gc=x.evaluate_A(model,arr,config)
            row.update(metrics)
            row['false_A_energy']=np.sum(arr[:,off&~c['data']['truth']['mask']]**2)
            row['inactive_truth_GC_energy']=np.sum(c['data']['true_gc'][:,off&~c['data']['truth']['mask']]**2)
        rows.append(row)
    return rows


def group_plan(bundle,case):
    c=bundle['c']
    obs,ess=w.pools(case['mem'],case['obs'])['OBS-CHANGE-AWARE']
    compatibility=case['mem']['changes'][-1] if case['mem']['changes'] else 1.
    common=z.groups(case['post'],case['obs'],obs,c['a'],c['protected'],compatibility)
    return common,obs,ess


def plan(bundle,evidence,method,floor,swaps=None):
    c=bundle['c']; support=c['protected'].copy()
    if swaps is None:
        swaps=z.choose_swap(evidence,support,bundle['rank'],3 if method=='SUPPORT-ROW-LOCAL' else 5,
                            method=='SUPPORT-ROW-LOCAL') if method in (*SUPPORT,*INTEGRATED) and method!='AMPLITUDE-DIRECTION' else []
    for new,old in swaps:
        support[old]=False; support[new]=True
    assert support.sum()==c['protected'].sum()==20
    dimension,only,ort=DIRECTIONS.get(method,(1,False,.10) if method in INTEGRATED and method!='SUPPORT-AMPLITUDE' else (0,False,0.))
    direction_source='posterior' if method=='POST-DIRECTION' else 'fused'
    incoming_source={'SUPPORT-INCOMING-POST':'posterior','SUPPORT-INCOMING-EXISTING':'existing'}.get(method,'fused')
    axes=z.basis(c['A'],evidence,support,{new for new,_ in swaps},dimension,floor,direction_source,incoming_source)
    demotion={'SUPPORT-SHRINK':'shrink','SUPPORT-HARD':'hard'}.get(method,'soft')
    return dict(support=support,swaps=swaps,axes=axes,only=only,ort=ort,demotion=demotion,
                radial=0. if method in ('SUPPORT-ONLY','POST-DIRECTION','SUPPORT-DIRECTION') else .20)


def refine(bundle,case,plan,floor,posterior_only=False,latent=False,radial=None,scale=None):
    c=bundle['c']
    post=bundle['latent'] if latent else case['post']
    obs=post if posterior_only or latent else w.pools(case['mem'],case['obs'])['OBS-CHANGE-AWARE'][0]
    scalar=0. if posterior_only or latent else (plan['radial'] if radial is None else radial)
    scale=plan.get('scale',1.) if scale is None else scale
    arr,gamma,rows=z.refine(c['A'],post,obs,plan['axes'],plan['support'],plan['swaps'],floor,d.q.RADIUS,
                           scalar,0. if posterior_only or latent else plan['ort'],demotion=plan['demotion'],direction_only=plan['only'])
    if scale<1.:
        arr=c['A']+scale*(arr-c['A']); gamma*=scale
        if plan['only']:
            group=plan['support']
            arr[:,group]*=np.linalg.norm(c['A'][:,group],axis=0)/np.maximum(np.linalg.norm(arr[:,group],axis=0),1e-30)
        if d.q.var_companion_spectral_radius(arr)>=d.q.RADIUS:
            arr=c['A']; gamma=0.
    return arr,gamma,rows


def spectral_action(config,c,A):
    original=c['A']; change=A-original
    norm=np.linalg.norm(change)
    if norm<=1e-14:
        return np.zeros(3),0.,0.
    step=1e-5/norm
    spectral=lambda a:r.s.g.A.spectra(dict(A=a,Q=c['data']['param']['Q']),config)
    base=spectral(original)
    derivative=(spectral(original+step*change)-spectral(original-step*change))/(2*step)
    check=(spectral(original+.5*step*change)-spectral(original-.5*step*change))/step
    residual=np.linalg.norm(check-derivative)/max(np.linalg.norm(derivative),1e-30)
    if residual>5e-3:
        raise ArithmeticError('41Z spectral action finite-difference check failed')
    error=np.linalg.norm(spectral(A)-base-derivative)/max(np.linalg.norm(derivative),1e-30)
    return np.array([np.linalg.norm(part[:,d.q.OFF]) for part in np.array_split(derivative,3)]),residual,error


def annotated(config,bundle,A,method,support,gamma):
    c=bundle['c']; active=c['data']['truth']['mask']&d.q.OFF
    metrics,gc=x.evaluate_A(c,A,config)
    row=dict(c['meta'],method=method,gamma=gamma,correct_protected=int((active&support).sum()),
             false_protected=int((~active&support).sum()),missed_active=int((active&~support).sum()),
             support_precision=(active&support).sum()/max(support.sum(),1),support_recall=(active&support).sum()/active.sum(),
             turnover=int((support&~c['protected']).sum()),**metrics)
    return row,r.spectra_rows(c['meta'],method,gc,c['data']['true_gc'])


def candidate_tables(bundle,evidence):
    c=bundle['c']; protected=c['protected']; actual=c['data']['truth']['mask']&d.q.OFF
    missed=actual&~protected
    groups=[]; ranks=[]
    for key,e in evidence.items():
        groups.append(dict(c['meta'],target=key[0],source=key[1],protected=bool(protected[key]),active=bool(actual[key]),
            posterior_norm=np.linalg.norm(e['posterior']),local_norm=np.linalg.norm(e['local']),
            pooled_norm=np.linalg.norm(e['pooled']),agreement=e['agreement'],condition=e['condition'],
            rank=e['rank'],minimum=e['minimum'],coherence=e['coherence'],uncertainty=e['uncertainty'],
            initial_magnitude=np.linalg.norm(e['coefficient']),**e['scores']))
    for name in z.RANKS:
        order=sorted([key for key in evidence if not protected[key]],key=lambda key:(-evidence[key]['scores'][name],key))
        for j,key in enumerate(order,1):
            ranks.append(dict(c['meta'],method=name,target=key[0],source=key[1],rank=j,missed_active=bool(missed[key]),
                              score=evidence[key]['scores'][name]))
    return groups,ranks


def structural(config,bundle,methods,floor,transition_arrays,expanded=False,spectral_model=None,radial_weights=None):
    c=bundle['c']; maps=c['protected']; base=c['A']; truth=c['data']['truth']['A']
    common,_,ess=group_plan(bundle,bundle)
    evidence,ranking=candidate_tables(bundle,common)
    output=dict(evidence=evidence,ranking=ranking,recovery=[],frequency=[],actions=[],axes=[],incoming=[],spectral=[],oracles=[],risk=[])
    named={name:plan(bundle,common,name,floor) for name in methods}
    if radial_weights:
        for name in ('SUPPORT-AMPLITUDE','AMPLITUDE-DIRECTION','FULL-ADAPTIVE-SUBSPACE','FULL-ADAPTIVE-SPECTRAL'):
            if name in named:
                named[name]['radial']=radial_weights
    for name in ('BASE',x.POST,'PROJECTED-BIAS-AWARE-RELIABILITY','PROJECTED-COEFFICIENT-SPECTRAL'):
        arr=transition_arrays.get(name,base)
        row,frequency=annotated(config,bundle,arr,name,maps,1.)
        output['recovery'].append(row); output['frequency'].extend(frequency)
    protected_magnitude=np.median(np.linalg.norm(base,axis=0)[maps])
    for name,design in named.items():
        started=perf_counter()
        arr,gamma,details=refine(bundle,bundle,design,floor)
        if name in ('SPECTRAL-DIRECTION','FULL-ADAPTIVE-SPECTRAL') or expanded:
            bands,check,linear_error=spectral_action(config,c,arr)
            feat=spectral_features(base,arr,bands)
            if spectral_model is not None and name in ('SPECTRAL-DIRECTION','FULL-ADAPTIVE-SPECTRAL'):
                harm=float(feat@spectral_model)
                if harm>0:
                    design['scale']=.5
                    arr,gamma,details=refine(bundle,bundle,design,floor,scale=.5)
            output['spectral'].append(dict(c['meta'],method=name,low=bands[0],mid=bands[1],high=bands[2],
                                          FD_relative_error=check,linearization_error=linear_error))
        if c['meta']['scenario']=='N2-08' and c['meta']['window_end']==6000 and name in ('SUPPORT-ONLY','SPECTRAL-DIRECTION'):
            output['spectral'].extend(coordinate_sensitivities(config,c,design,name))
        radio=design['support'] if gamma else maps
        row,frequency=annotated(config,bundle,arr,name,radio,gamma)
        row.update(seconds=perf_counter()-started,effective_transitions=ess,coverage=len(details),
                   attempted_swaps=len(design['swaps']),relative_amplitude_floor=floor/max(protected_magnitude,1e-30))
        output['recovery'].append(row); output['frequency'].extend(frequency)
        if expanded:
            base_eval=output['recovery'][0]
            harm=(row['GC_RMSE_high']-base_eval['GC_RMSE_high'])/max(base_eval['GC_RMSE_high'],1e-30)
            output['risk'].append(dict(c['meta'],method=name,features=feat,target=harm))
        for new,old in design['swaps']:
            output['actions'].append(dict(c['meta'],method=name,in_target=new[0],in_source=new[1],out_target=old[0],
                out_source=old[1],accepted=bool(gamma),demotion=design['demotion'],
                incoming_active=bool(c['data']['truth']['mask'][new]),outgoing_active=bool(c['data']['truth']['mask'][old])))
            output['incoming'].append(dict(c['meta'],method=name,target=new[0],source=new[1],
                initial_amplitude=np.linalg.norm(base[:,new[0],new[1]]),final_amplitude=np.linalg.norm(arr[:,new[0],new[1]]),
                uncertainty=common[new]['uncertainty'],lag_group_RMSE=np.sqrt(np.mean((arr[:,new[0],new[1]]-truth[:,new[0],new[1]])**2))))
        for key,axes in design['axes'].items():
            i,j=key
            old=base[:,i,j]; new=arr[:,i,j]; expect=truth[:,i,j]
            oracle=np.linalg.norm(expect); new_norm=np.linalg.norm(new)
            cos=float(new@expect/max(new_norm*oracle,1e-30)) if oracle and new_norm else np.nan
            angle=float(np.arccos(np.clip(old@new/max(np.linalg.norm(old)*new_norm,1e-30),-1,1))) if np.linalg.norm(old)*new_norm else np.nan
            output['axes'].append(dict(c['meta'],method=name,target=i,source=j,k=axes.shape[1]-1,angular_change=angle,
                true_direction_cosine=cos,amplitude_error=new_norm-oracle,coefficient_RMSE=np.sqrt(np.mean((new-expect)**2)),
                orthogonal_movement=np.linalg.norm(axes[:,1:].T@(new-old)),gamma=gamma))
    if any(name in SUPPORT for name in methods):
        active=c['data']['truth']['mask']&d.q.OFF
        incoming=sorted([k for k in common if active[k] and not maps[k]],key=lambda k:(-np.linalg.norm(truth[:,k[0],k[1]]),k))[:4]
        outgoing=sorted([k for k in common if maps[k] and not active[k]],key=lambda k:(np.linalg.norm(base[:,k[0],k[1]]),k))[:4]
        # A bounded oracle evaluates actual held parameter updates over at most nine pairs.
        trials=[]
        for new in incoming[:3]:
            for old in outgoing[:3]:
                design=plan(bundle,common,'SUPPORT-ONLY',floor,[(new,old)])
                arr,gamma,_=refine(bundle,bundle,design,floor)
                row,_=annotated(config,bundle,arr,'ORACLE-SWAP-1',design['support'] if gamma else maps,gamma)
                trials.append(dict(row,incoming=list(new),outgoing=list(old),scope='TOP_3_BY_3'))
        if trials:
            output['oracles'].append(min(trials,key=lambda row:row['GC_NRMSE']))
        for count in (2,4):
            if count==4 and output['oracles'] and output['oracles'][0]['GC_NRMSE']<output['recovery'][0]['GC_NRMSE']:
                break
            if min(len(incoming),len(outgoing))>=count:
                design=plan(bundle,common,'SUPPORT-ONLY',floor,list(zip(incoming[:count],outgoing[:count])))
                arr,gamma,_=refine(bundle,bundle,design,floor)
                row,_=annotated(config,bundle,arr,f'ORACLE-SWAP-{count}',design['support'] if gamma else maps,gamma)
                output['oracles'].append(dict(row,scope='TRUTH_STRUCTURAL_ACTION'))
    return output,named


def spectral_features(A,proposal,bands):
    return np.r_[1.,np.log1p(bands),np.linalg.norm(proposal-A)]


def coordinate_sensitivities(config,c,design,method):
    """A bounded worked example for each active kind of parameter coordinate."""
    A=c['A']
    q=c['data']['param']['Q']
    spectral=lambda arr:r.s.g.A.spectra(dict(A=arr,Q=q),config)
    coordinates={}
    incoming={new for new,_ in design['swaps']}
    for key,matrix in design['axes'].items():
        coordinates.setdefault('incoming' if key in incoming else 'radial',(key,matrix[:,0]))
        if matrix.shape[1]>1:
            coordinates.setdefault('orthogonal',(key,matrix[:,1]))
    for _,key in design['swaps']:
        vec=A[:,key[0],key[1]]
        if np.linalg.norm(vec)>1e-12:
            coordinates.setdefault('outgoing_shrink',(key,-vec/np.linalg.norm(vec)))
    rows=[]
    for kind,(key,vec) in coordinates.items():
        axis=np.zeros_like(A); axis[:,key[0],key[1]]=vec
        step=1e-5
        full=(spectral(A+step*axis)-spectral(A-step*axis))/(2*step)
        half=(spectral(A+.5*step*axis)-spectral(A-.5*step*axis))/step
        disagreement=np.linalg.norm(full-half)/max(np.linalg.norm(half),1e-30)
        if disagreement>5e-3:
            raise ArithmeticError('41Z coordinate spectral derivative did not stabilize')
        bands=[np.linalg.norm(part[:,d.q.OFF]) for part in np.array_split(half,3)]
        rows.append(dict(c['meta'],method=method,coordinate=kind,target=key[0],source=key[1],low=bands[0],mid=bands[1],
                         high=bands[2],FD_relative_error=disagreement,step=step))
    return rows


def spectral_risk(rows):
    if not rows or len({row['seed'] for row in rows})!=3 or any(row['partition']!='TRAIN' for row in rows):
        return None
    X=np.stack([row['features'] for row in rows]); truth=np.array([row['target'] for row in rows])
    return np.linalg.solve(X.T@X+np.diag([0.,1.,1.,1.,1.]),X.T@truth).tolist()


def revised_case(config,bundle,case,designs,floor,ideals):
    c=bundle['c']; A=c['A']; truth=c['data']['truth']['A']; off=d.q.OFF
    rows=[]; edge_rows=[]
    for name,design in designs.items():
        ideal=ideals[name]
        mask=design['support'].copy()
        for _,old in design['swaps']:
            mask[old]=True
        outputs=[]
        for posterior in (False,True):
            arr,gamma,covered=refine(bundle,case,design,floor,posterior_only=posterior)
            outputs.append(arr)
            losses=np.mean((arr[:,mask]-ideal[:,mask])**2)
            metrics,_=x.evaluate_A(c,arr,config)
            table=dict(c['meta'],draw=case['draw'],method=name,arm='MATCHED_POST' if posterior else 'FUSED',
                scope='REVISED_SUBSPACE',dimensions=sum(a.shape[1] for a in design['axes'].values()),
                MSE=losses,common_A_MSE=np.mean((arr[:,off]-truth[:,off])**2),gamma=gamma,
                coverage=len(covered),spectral_radius=metrics['spectral_radius'],
                inactive_direct_GC_SSE=metrics['inactive_direct_GC_SSE'],inactive_A_RMSE=metrics['inactive_A_RMSE'],
                amplitude_RMSE=metrics['amplitude_RMSE'])
            rows.append(table)
        for (i,j),axes in design['axes'].items():
            if axes.shape[1]<2:
                continue
            for posterior,arr in zip((False,True),outputs):
                vector=axes[:,1:].T@(arr[:,i,j]-ideal[:,i,j])
                for k,value in enumerate(vector):
                    edge_rows.append(dict(c['meta'],method=name,target=i,source=j,direction=k,draw=case['draw'],
                        arm='MATCHED_POST' if posterior else 'FUSED',orthogonal_error=value))
    return rows,edge_rows
