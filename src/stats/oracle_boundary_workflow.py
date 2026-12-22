"""37I's six frozen diagnostic phases; no production estimator is invoked."""
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.oracle_boundary_support import HROOT,PHASES,SELECTORS,unit,file_hash,atomic_json,atomic_csv
from src.stats.oracle_boundary_geometry import load_original_pool,describe,master_pool,normalize,pareto_shortlist
from src.stats.oracle_boundary_metrics import robust_gate,coarse_gate
from src.stats.oracle_boundary_jobs import run_job,ComputeLimit
from src.ssm.gp_ard_simulation import generalized_network
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.varx.varx_generator import generate_colored_input
from src.utils.pipeline_resource_monitor import PipelineResourceMonitor


class ReproductionFailure(RuntimeError):
    pass


class Study:
    def __init__(self,root,config,digest,monitor,progress):
        self.root,self.config,self.digest,self.monitor,self.progress=Path(root),config,digest,monitor,progress
        self.geometries={}
        self.evaluations={}
        self.costs={}
        self.gramians={}
        self.uses={phase:[] for phase in PHASES}
        self.gates={}
        self.coarse={}
        self.refinement=[]
        self.confirmations={}
        self.phase=0
        self.status=None
        self.reason=None
        self.original=None
        self.current={}
        self.audit_geometries=[]
        self.audit_failures=[]
        self.selected=None

    def save_unit(self,name,factory):
        value=unit(self.root,self.digest,name)
        if value is None:
            value=factory()
            with self.monitor.stage('CHECKPOINT_WRITE'):
                unit(self.root,self.digest,name,lambda:value)
        return value

    def job(self,kind,meta,inputs,**extra):
        hashes={str(self.root/'artifacts'/(name+'.pkl')):file_hash(self.root/'artifacts'/(name+'.pkl')) for name in inputs}
        # Historical/source guards are pinned even across partially completed runs.
        hashes.update(json.loads((self.root/'historical_input_hashes.json').read_text()))
        return {'kind':kind,'config':self.config,'meta':meta,'input_hashes':hashes,**extra}

    def run_job(self,name,job):
        value,cost=run_job(self.root,self.digest,name,job,self.monitor,self.progress)
        self.costs[name]=cost
        return value

    def remember_geometry(self,name,value):
        self.geometries[name]=value
        return name

    def phase_done(self,index):
        self.phase=index+1
        self.progress.set(f'Phase {index} complete; {len(self.evaluations)} unique oracle passes',self.phase)
        self.save()
        from src.stats.oracle_boundary_reporting import write_tables
        write_tables(self)

    def save(self):
        atomic_json({'primary_status':'RUNNING' if self.status is None else self.status,'completed_phases':self.phase,
            'completed_unique_oracle_passes':len(self.evaluations),'reason':self.reason,'gates':self.gates},self.root/'progress_status.json')
        atomic_csv(list(self.costs.values()) or [{'status':'NOT_RUN'}],self.root/'work_unit_resources.csv')
        atomic_csv([{'geometry_name':name,'SHA256':file_hash(self.root/'artifacts'/(name+'.pkl')),
            **g['summary']} for name,g in self.geometries.items()] or [{'status':'NOT_RUN'}],self.root/'geometry_manifest.csv')

    def phase0(self):
        with self.monitor.stage('LOAD_HISTORICAL_GEOMETRY'):
            C=np.load(HROOT/'C_synthetic_meg.npy',allow_pickle=False)
            hashes=json.loads((HROOT/'geometry_hashes.json').read_text())
            if C.shape!=(155,84) or file_hash(HROOT/'C_synthetic_meg.npy')!=hashes['C_npy_SHA256']:
                raise ReproductionFailure('Exact 37H matrix shape/hash failed')
            self.original=load_original_pool()
            if not np.array_equal(C,self.original['C']):
                raise ReproductionFailure('37H .npy and immutable geometry artifact differ')
        original=self.original
        value=describe(C,{'geometry_id':'CURRENT_SELECTOR_336_84','selector':'CURRENT_SELECTOR','candidate_pool':336,
            'gamma':original['summary']['global_gamma'],'unscaled_median_gain':original['summary']['unscaled_new_median_whitened_gain'],
            'coherence_relaxed':False,'exact_37H_matrix':True},self.config,self.monitor)
        saved=pd.read_csv(HROOT/'geometry_summary.csv').iloc[0]
        targets={'rank':84,'condition_number':305.9992469,'entropy_effective_rank':18.6203235,
            'stable_rank':6.3140533,'max_abs_coherence':.8482223,'scaled_median_gain':1.2627405}
        checks={key:bool(np.isclose(value['summary'][key],target,rtol=1e-8,atol=1e-6)) for key,target in targets.items()}
        checks['historical_full_precision']=all(np.isclose(value['summary'][k],saved[k],rtol=1e-10,atol=1e-12) for k in targets if k!='scaled_median_gain')
        atomic_json({'passed':bool(all(checks.values())),'checks':checks,'reproduced':value['summary']},self.root/PHASES[0]/'geometry_reproduction.json')
        if not all(checks.values()):
            raise ReproductionFailure('37H static quantities or reference gain did not reproduce')
        name='geometry_CURRENT_SELECTOR_336_84'
        self.save_unit(name,lambda:value)
        self.remember_geometry(name,value)
        self.current[84]=name
        self.save_unit('original_pool',lambda:{'positions':original['source_positions'],'orientations':original['source_orientations'],
            'forward':original['candidate_forward']})
        rng_before=np.random.get_state()
        python_before=random.getstate()
        disabled=PipelineResourceMonitor(self.root/'resources/disabled',enabled=False)
        with disabled.stage('SELF_TEST'):
            off=np.arange(16,dtype=float)**2
        with self.monitor.stage('MONITOR_SELF_TEST'):
            on=np.arange(16,dtype=float)**2
        try:
            with self.monitor.stage('MONITOR_SELF_TEST_EXPECTED_EXCEPTION'):
                raise RuntimeError('intentional monitor flush test')
        except RuntimeError:
            pass
        after=np.random.get_state()
        identical=(rng_before[0]==after[0] and np.array_equal(rng_before[1],after[1]) and rng_before[2:]==after[2:]
            and python_before==random.getstate())
        if not np.array_equal(off,on) or not identical:
            raise ReproductionFailure('Lightweight monitoring reproducibility self-test failed')
        stage0=json.loads((HROOT/'stage0_validation.json').read_text())
        if not stage0['passed'] or not stage0['monitoring_numerically_identical']:
            raise ReproductionFailure('Historical monitor validation was not successful')
        atomic_json({'passed':True,'numerical_identity':True,'global_random_state_unchanged':identical,
            'exception_flush_exercised':True,'historical_37H_stage0_reused':True,'production_fits_run':0},self.root/PHASES[0]/'monitor_self_test.json')
        self.gates['historical_reproduction']={'passed':True,'C_npy_SHA256':hashes['C_npy_SHA256']}

    def geometry(self,m):
        if m in self.current:
            return self.current[m]
        name=f'geometry_CURRENT_SELECTOR_336_{m}'
        meta={'M_x':m,'method':'GEOMETRY_ONLY','dataset_id':f'geometry-current-{m}'}
        value=self.run_job(name,self.job('geometry',meta,['original_pool'],pool_name='original_pool',M_x=m,pool_size=336,selector='CURRENT_SELECTOR'))
        self.remember_geometry(name,value)
        self.current[m]=name
        return name

    def network(self,m,seed):
        name=f'network_{m}_{seed}'
        def generate():
            with self.monitor.stage('NETWORK_GENERATION',network=seed,M_x=m):
                A,mask,audit=generalized_network(m,seed,5,self.config['inherited']['lag_extension'])
                rng=np.random.default_rng(seed+19)
                B=np.array([rng.normal(0,scale,(m,1)) for scale in self.config['inherited']['B_scales']])
                return {'A':A,'mask':mask,'B':B,'Q':.5*np.eye(m),'audit':{**audit,'network':seed,'M_x':m,
                    'active_offdiagonal_groups':int(mask.sum()),'density_setting':.05,'B_seed':seed+19}}
        net=self.save_unit(name,generate)
        return name,net

    def trajectory(self,m,seed,network_name,geometry_name):
        name=f'trajectory_{m}_{seed}'
        def simulate():
            with self.monitor.stage('DATA_SIMULATION',network=seed,M_x=m):
                net=unit(self.root,self.digest,network_name)
                geometry=self.geometries[geometry_name]
                settings=self.config['inherited']
                u=generate_colored_input(self.config['T']+settings['burn_in'],settings['input_AR_coefficient'],settings['input_noise_std'],random_seed=seed+200)
                data=generate_ssm_varx_p_data(net['A'],net['B'],u,net['Q'],geometry['R'],C=geometry['C'],
                    burn_in=settings['burn_in'],random_seed=seed+300)
                return {'x':data['x'],'u':data['u'],'input_seed':seed+200,'process_seed':seed+300}
        self.save_unit(name,simulate)
        return name

    def oracle(self,geometry_name,m,seed,rep,observation_seed,phase):
        network_name,net=self.network(m,seed)
        trajectory_name=self.trajectory(m,seed,network_name,geometry_name)
        geometry=self.geometries[geometry_name]
        ident=f'{geometry["geometry_id"]}_{seed}_{rep}'
        name='oracle_'+ident
        meta={'geometry_id':geometry['geometry_id'],'M_x':m,'network':seed,'replicate':rep,
            'observation_seed':observation_seed,'method':'TRUE_PARAMETER_ORACLE','dataset_id':ident,
            'selector':geometry['summary']['selector'],'candidate_pool':geometry['summary'].get('candidate_pool',0)}
        gramian_name='gramian_'+geometry['geometry_id']+'_'+str(seed)
        if gramian_name not in self.gramians:
            self.gramians[gramian_name]=self.run_job(gramian_name,self.job('gramian',meta,[geometry_name,network_name],
                geometry_name=geometry_name,network_name=network_name))
        if name not in self.evaluations:
            value=self.run_job(name,self.job('oracle',meta,[geometry_name,network_name,trajectory_name],geometry_name=geometry_name,
                network_name=network_name,trajectory_name=trajectory_name,observation_seed=observation_seed))
            self.costs[name].update(filter_seconds=value['arrays']['filter_seconds'],RTS_seconds=value['arrays']['RTS_seconds'],
                SPD_Cholesky_fallback_count=value['arrays']['SPD_Cholesky_fallback_count'],work_unit_kind='oracle')
            self.evaluations[name]=value['evaluation']
            del value
            self.save()
        if name not in self.uses[phase]:
            self.uses[phase].append(name)
        return self.evaluations[name]['smoothed']

    def exact_rows(self,geometry_name,phase,reps=3):
        rows=[]
        for n,seed in enumerate(self.config['exact_networks']):
            for rep in range(reps):
                obs=self.config['exact_observation_seeds'][str(seed)][rep]
                rows.append(self.oracle(geometry_name,84,seed,rep,obs,phase))
        return rows

    def boundary_rows(self,m,phase,reps=1):
        geometry_name=self.geometry(m)
        rows=[]
        for n in range(3):
            seed=3900000+1000*m+n
            for rep in range(reps):
                obs=3950000+1000*m+100*n+rep
                rows.append(self.oracle(geometry_name,m,seed,rep,obs,phase))
        return rows

    def coarse_point(self,m,phase):
        rows=self.boundary_rows(m,phase)
        passed=coarse_gate(rows)
        self.coarse[m]={'M_x':m,'passed':passed,'decision':'COARSE_DYNAMIC_PASS' if passed else 'COARSE_DYNAMIC_FAIL'}
        return passed

    def phase1(self):
        rows=self.exact_rows(self.current[84],PHASES[1])
        gate=robust_gate(rows)
        gate['status']='EXACT_84_DYNAMICALLY_QUALIFIED' if gate['qualified'] else 'EXACT_84_DYNAMICALLY_NOT_QUALIFIED'
        self.gates['exact84']=gate
        atomic_json(gate,self.root/PHASES[1]/'exact84_gate.json')

    def phase2(self):
        for m in self.config['grid']:
            self.coarse_point(m,PHASES[2])
            self.save()

    def phase3(self):
        coarse=sorted(self.coarse)
        reversals=[{'lower_Mx':a,'higher_Mx':b} for a,b in zip(coarse,coarse[1:]) if not self.coarse[a]['passed'] and self.coarse[b]['passed']]
        passed=[m for m in coarse if self.coarse[m]['passed']]
        if not passed:
            bracket={'status':'BOUNDARY_BELOW_20_UNDER_155_SENSOR_GEOMETRY','M_pass':None,'M_fail':20}
            confirm=[20]
        else:
            lo=max(passed)
            failed=[m for m in coarse if m>lo and not self.coarse[m]['passed']]
            if not failed:
                bracket={'status':'BOUNDARY_AT_OR_ABOVE_84','M_pass':lo,'M_fail':None}
                confirm=[lo]
            else:
                hi=min(failed)
                while hi-lo>1:
                    mid=(lo+hi)//2
                    decision=self.coarse_point(mid,PHASES[3])
                    self.refinement.append({'M_pass_before':lo,'M_fail_before':hi,'M_mid':mid,'passed':decision})
                    if decision:
                        lo=mid
                    else:
                        hi=mid
                    self.save()
                bracket={'status':'INTEGER_COARSE_BRACKET_LOCALIZED','M_pass':lo,'M_fail':hi}
                confirm=[lo,hi]+([lo-1] if lo>20 and self.config['confirm_pass_minus_one'] else [])
        for m in dict.fromkeys(confirm):
            self.confirmations[m]=robust_gate(self.boundary_rows(m,PHASES[3],3))
        robust=[m for m,g in self.confirmations.items() if g['qualified']]
        static=[g['summary']['M_x'] for name,g in self.geometries.items() if name in self.current.values() and g['summary']['static_qualified']]
        largest=max(robust) if robust else None
        self.gates['boundary']={'coarse_bracket':bracket,'nonmonotone_coarse_reversals':reversals,
            'confirmations':self.confirmations,'M_x_star':largest,'M_x_static_star':max(static) if static else None,
            'delta_M':largest-max(static) if largest is not None and static else None,
            'interpretation':'largest tested robustly confirmed dimension; untested dimensions are not asserted to pass',
            'above_84_not_tested':True}
        atomic_json(self.gates['boundary'],self.root/PHASES[3]/'boundary_summary.json')

    def phase4(self):
        name='geometry_GAUSSIAN_84'
        def generate():
            raw=np.random.default_rng(self.config['gaussian_seed']).normal(size=(155,84))
            C,gain=normalize(raw,self.config['gain_reference'],.6*np.eye(155))
            return describe(C,{'geometry_id':'GAUSSIAN_84','selector':'GAUSSIAN','candidate_pool':84,**gain},self.config,self.monitor)
        self.remember_geometry(name,self.save_unit(name,generate))
        self.gates['Gaussian']=robust_gate(self.exact_rows(name,PHASES[4]))

    def phase5(self):
        pool_name='master_pool'
        self.save_unit(pool_name,lambda:master_pool(self.original,self.config,self.monitor))
        for count in self.config['pools']:
            for selector in SELECTORS:
                name=f'geometry_{selector}_{count}_84'
                if name in self.geometries:
                    self.audit_geometries.append(name)
                    continue
                meta={'M_x':84,'method':'GEOMETRY_ONLY','dataset_id':name,'selector':selector,'candidate_pool':count}
                try:
                    geometry=self.run_job(name,self.job('geometry',meta,[pool_name],pool_name=pool_name,M_x=84,pool_size=count,selector=selector))
                except ComputeLimit as error:
                    if selector!='LOGDET_SELECTOR' or str(error)!='hard wall time':
                        raise
                    self.audit_failures.append({'candidate_pool':count,'selector':selector,'status':'LOGDET_SELECTOR_COMPUTE_LIMITED','reason':str(error)})
                    continue
                self.remember_geometry(name,geometry)
                self.audit_geometries.append(name)
                self.save()
        geometries=[self.geometries[name] for name in self.audit_geometries]
        shortlist=pareto_shortlist(geometries,self.config['shortlist_limit'])
        eligible=[]
        for geometry in shortlist:
            name=next(name for name in self.audit_geometries if self.geometries[name] is geometry)
            rows=self.exact_rows(name,PHASES[5],1)
            if coarse_gate(rows):
                eligible.append((name,rows))
        if eligible:
            eligible.sort(key=lambda item:(-min(r['q10_source_correlation'] for r in item[1]),
                -float(np.mean([r['global_correlation'] for r in item[1]])),float(np.mean([r['normalized_state_MSE'] for r in item[1]])),
                self.geometries[item[0]]['summary']['candidate_pool'],SELECTORS.index(self.geometries[item[0]]['summary']['selector'])))
            self.selected=eligible[0][0]
            record={'geometry_name':self.selected,'geometry_id':self.geometries[self.selected]['geometry_id'],
                'SHA256':file_hash(self.root/'artifacts'/(self.selected+'.pkl')),'selected_before_confirmation':True,
                'coarse_selection_metrics':eligible[0][1]}
            path=self.root/PHASES[5]/'selected_geometry.json'
            previous=json.loads(path.read_text()) if path.exists() else {}
            if previous.get('selected_before_confirmation') and previous!=record:
                raise ValueError('Frozen diagnostic geometry selection changed')
            atomic_json(record,path)
            self.gates['selected_geometry']=robust_gate(self.exact_rows(self.selected,PHASES[5]))
        else:
            self.gates['selected_geometry']={'qualified':False,'status':'NO_SHORTLISTED_GEOMETRY_COARSE_QUALIFIED'}
            atomic_json(self.gates['selected_geometry'],self.root/PHASES[5]/'selected_geometry.json')
        self.gates['geometry_audit']={'candidate_geometries':len(geometries),'shortlist':[g['geometry_id'] for g in shortlist],
            'selected':self.selected,'tested_search_is_finite':True}

    def run(self):
        for index,operation in enumerate((self.phase0,self.phase1,self.phase2,self.phase3,self.phase4,self.phase5)):
            with self.monitor.stage(f'PHASE_{index}'):
                operation()
            self.phase_done(index)
        if self.gates['exact84']['qualified']:
            return 'EXACT_84_DYNAMICALLY_QUALIFIED'
        if self.gates['selected_geometry']['qualified']:
            return 'CURRENT_SELECTOR_LIMITS_84_BUT_GEOMETRY_CAN_SUPPORT_IT'
        if not self.gates['Gaussian']['qualified']:
            return 'DIMENSION_SAMPLE_REGIME_LIMITS_84_EVEN_WITH_RANDOM_MIXING'
        if not self.gates['selected_geometry']['qualified']:
            return 'SYNTHETIC_MEG_FORWARD_MODEL_LIMITS_84_AT_MATCHED_SNR'
        return 'DYNAMIC_BOUNDARY_BELOW_84_CURRENT_SELECTOR'
