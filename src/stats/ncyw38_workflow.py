"""38I complete independent development/confirmation; conditional DEV profiles."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import pandas as pd
from src.stats.ncyw38_support import *
from src.stats.ncyw38_gates import development_gate
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.ssm.hybrid_gp_refit import array_hash


def candidate_manifest(values,historical_panel):
    """The ordinary TOP2 membership is invariant to every truth label."""
    known={(int(r['network_seed']),int(r['replicate']),float(r['rho_u']),int(r['target']),int(r['source'])) for r in historical_panel}
    rows=[]
    for value in values:
        for edge in value['edges']:
            identity=tuple(edge[k] for k in ('network_seed','replicate','rho_u','target','source'))
            diagnostic=identity in known
            if not edge['NC_escape2'] and not diagnostic:
                continue
            if edge['selected_38f']:
                raise ValueError('38I profile candidate is not excluded by 38F')
            rows.append(dict(edge,candidate_role='NC_ESCAPE2_TRUTH_FREE' if edge['NC_escape2'] else 'TRUTH_DIAGNOSTIC_ONLY',
                is_truth_free_candidate=bool(edge['NC_escape2']),is_historical_truth_diagnostic=diagnostic,
                production_selection_used_truth=False,diagnostic_panel_selection_used_truth=diagnostic))
    if not known.issubset({tuple(r[k] for k in ('network_seed','replicate','rho_u','target','source')) for r in rows}):
        raise ValueError('Historical six-edge diagnostic panel is not matched to development datasets')
    return rows


class Study:
    def __init__(self,root,cfg,digest,executor,progress,report=None):
        self.root,self.cfg,self.digest,self.executor,self.progress=root,cfg,digest,executor,progress
        self.report=report

    def prepare(self,case_list):
        for c in case_list:
            prepare_case(self.root,self.digest,*c)
        rows=[]
        for scope in ('DEV','CONF'):
            for n,r,rho in cases(scope):
                value=unit(self.root,self.digest,'DATA_'+key(n,r,rho))
                if value:
                    rows.append(dict(metadata(n,r,rho,'INPUT'),**{f+'_SHA256':array_hash(value['data'][f])
                        for f in ('A','B','Theta_true','Q','R','C','u','x','y','input_prehistory')}))
        atomic_csv(rows,self.root/'dataset_manifest.csv')

    def values(self,case_list):
        return [unit(self.root,self.digest,'CASE_'+key(*c)) for c in case_list]

    def batch(self,jobs,label,total=None):
        if hasattr(self.progress,'phase'):
            self.progress.phase(label,total if total is not None else len(jobs))
        done=0
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures={pool.submit(self.executor.run,name,spec):spec for name,spec in jobs}
            try:
                for future in as_completed(futures):
                    value,_=future.result()
                    if not value['completed']:
                        raise ValueError('Partial work unit cannot satisfy a scientific case')
                    spec=futures[future]; done+=len(spec['edges']) if spec['kind']=='PROFILE' else 1
                    self.progress.done=done
                    if self.report:
                        self.report()
            except BaseException as error:
                self.executor.request_stop(str(error),getattr(error,'category','WORKER_FAILURE'))
                for future in futures:
                    future.cancel()
                raise

    def cases_batch(self,scope):
        case_list=cases(scope); self.prepare(case_list)
        jobs=[('CASE_'+key(*c),dict(kind='CASE',case_key=key(*c),meta=metadata(*c,'INDEPENDENT_METHOD_COMPARISON'))) for c in case_list]
        self.batch(jobs,scope+' MOMENTS')
        return self.values(case_list)

    def run(self):
        development=self.cases_batch('DEV')
        gate=development_gate(development)
        atomic_json(gate,self.root/'development_decision.json')
        if not gate['complete'] or not gate['summary']['numerically_valid']:
            return 'NC_VARX_NUMERICAL_GEOMETRY_FAILURE'
        if gate['INDEPENDENT_EDGE_SIGNAL_PRESENT']:
            panel=pd.read_csv(GROOT/'missed_active_rescue_summary.csv').to_dict('records')
            if len(panel)!=6 or any(int(r['replicate'])!=0 for r in panel):
                raise ValueError('38I requires the exact frozen six-instance historical diagnostic panel')
            manifest=candidate_manifest(development,panel)
            p=self.root/'profile_candidate_manifest.csv'
            if p.exists() and 'target' in pd.read_csv(p).columns:
                old=pd.read_csv(p)
                ids=['network_seed','replicate','rho_u','target','source','candidate_role']
                if old[ids].to_dict('records')!=pd.DataFrame(manifest)[ids].to_dict('records'):
                    raise ValueError('Frozen truth-free profile candidate manifest changed')
            atomic_csv(manifest,p)
            atomic_json(dict(opened=True,scope='DEV_ONLY',candidate_manifest_SHA256=file_hash(p),
                development_decision_SHA256=file_hash(self.root/'development_decision.json'),configuration_digest=self.digest),self.root/'profile_opening.json')
            jobs=[]
            for c in cases('DEV'):
                n,r,rho=c; edges=[e for e in manifest if (e['network_seed'],e['replicate'],e['rho_u'])==(n,r,rho)]
                if edges:
                    jobs.append(('PROFILE_'+key(*c),dict(kind='PROFILE',case_key=key(*c),edges=edges,meta=metadata(*c,'NC_DIRECTION_1D_PROFILE'))))
            self.batch(jobs,'DEV PROFILES',len(manifest))
        else:
            atomic_json(dict(opened=False,scope='DEV_ONLY',reason='Development independent-edge signal gate did not pass'),self.root/'profile_opening.json')
        atomic_json(dict(configuration_digest=self.digest,numerical_rules_frozen=True,profile_rule_frozen=True,
            development_complete=True,independent_signal_present=gate['INDEPENDENT_EDGE_SIGNAL_PRESENT']),self.root/'confirmation_opened.json')
        confirmation=self.cases_batch('CONF')
        if not all(v['numerically_valid'] for v in confirmation):
            return 'NC_VARX_NUMERICAL_GEOMETRY_FAILURE'
        return 'COMPLETED'
