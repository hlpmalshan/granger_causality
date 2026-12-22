"""Honest partial reports, the required pilot figures and a gated restart proposal."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.stats.gp_moment_meg_support import file_hash
from src.stats.opt38_support import noninterference

FIGURES=('A_change_vs_outer_iteration','alpha_change_vs_outer_iteration','B_change_vs_outer_iteration',
    'Q_change_vs_outer_iteration','likelihood_change_vs_outer_iteration','wall_time_by_optimizer',
    'smoother_calls_by_optimizer','runtime_breakdown_baseline_vs_opt','checkpoint_overhead',
    'alpha_max_vs_quantiles','offending_alpha_group_trace','alpha_rank_stability','screen_jaccard_vs_alpha_tolerance')


def figures(pilot):
    import matplotlib.pyplot as plt
    traces=[]
    inner=[]
    for name,result in pilot.jobs.items():
        state=result['model']._opt38_state
        traces.extend(dict(optimizer=name,**r) for r in state['trace'])
        inner.extend(dict(optimizer=name,**r) for r in state['inner_trace'])
    trace=pd.DataFrame(traces)
    atomic_csv(traces or [dict(execution_status='NOT_RUN')],pilot.root/'iteration_traces.csv')
    atomic_csv(inner or [dict(execution_status='NOT_RUN')],pilot.root/'inner_cycle_traces.csv')
    costs=pd.DataFrame([dict(optimizer=name,**result['cost']) for name,result in pilot.jobs.items()])
    alpha=pd.DataFrame(pilot.tables['alpha_convergence_diagnostics'])
    audit=pd.DataFrame(pilot.tables['stopping_rule_audit'])
    ranks=pd.DataFrame(pilot.rank_rows)
    for name in FIGURES:
        fig,ax=plt.subplots(figsize=(9,5))
        drawn=False
        key=name.removesuffix('_vs_outer_iteration')
        if name.endswith('_vs_outer_iteration') and len(trace):
            for label,group in trace.groupby('optimizer',sort=False):
                values=pd.to_numeric(group[key],errors='coerce').clip(lower=1e-16)
                ax.semilogy(group.outer_iteration,values,label=label)
            ax.axhline(1e-4,color='black',linestyle='--',label='original 1e-4 threshold')
            if key=='likelihood_change':
                ax.axhline(1e-6,color='grey',linestyle=':',label='candidate 1e-6')
            drawn=True
            ax.set_xlabel('outer iterations after this job start')
        elif name in ('wall_time_by_optimizer','smoother_calls_by_optimizer','checkpoint_overhead') and len(costs):
            field={'wall_time_by_optimizer':'numerical_fit_wall_seconds','smoother_calls_by_optimizer':'kalman_calls',
                'checkpoint_overhead':'checkpoint_seconds'}[name]
            ax.bar(costs.optimizer,costs[field])
            ax.tick_params(axis='x',rotation=65)
            ax.set_ylabel(field)
            drawn=True
        elif name=='runtime_breakdown_baseline_vs_opt' and len(costs):
            bottom=np.zeros(len(costs))
            for field in ('numerical_fit_wall_seconds','checkpoint_seconds','telemetry_seconds'):
                values=pd.to_numeric(costs.get(field,pd.Series(np.zeros(len(costs)))),errors='coerce').fillna(0).to_numpy()
                ax.bar(costs.optimizer,values,bottom=bottom,label=field)
                bottom+=values
            ax.tick_params(axis='x',rotation=65)
            drawn=True
        elif name in ('alpha_max_vs_quantiles','offending_alpha_group_trace') and len(alpha):
            fields=('alpha_change_max','alpha_change_q99','alpha_change_q95','alpha_change_q90','alpha_change_median') if name=='alpha_max_vs_quantiles' else ('offending_group_alpha',)
            selected=alpha[alpha.optimizer.isin(('REPLAY_200_TO_1200','REFERENCE_CONTINUATION'))].sort_values('iteration')
            if not len(selected):
                selected=alpha
            for field in fields:
                ax.semilogy(selected.iteration,selected[field],label=field)
            drawn=True
        elif name=='alpha_rank_stability' and len(trace) and 'alpha_rank_membership_patience' in trace:
            for label,group in trace.groupby('optimizer',sort=False):
                group=group.dropna(subset=['alpha_rank_membership_patience'])
                if len(group):
                    ax.plot(group.outer_iteration,group.alpha_rank_membership_patience,label=label)
            ax.axhline(20,color='black',linestyle='--')
            ax.set_ylabel('consecutive unchanged alpha top-8 memberships')
            drawn=True
        elif name=='alpha_rank_stability' and len(ranks):
            chosen=ranks[ranks.score=='ALPHA']
            ax.scatter(chosen.iteration if 'iteration' in chosen else np.arange(len(chosen)),chosen.Spearman,s=8)
            ax.set_ylabel('target-wise Spearman alpha-score correlation')
            drawn=True
        elif name=='screen_jaccard_vs_alpha_tolerance' and len(audit) and 'screen_Jaccard' in audit:
            ax.plot(audit.alpha_tolerance,audit.screen_Jaccard,'o-')
            ax.axhline(.99,color='black',linestyle='--')
            drawn=True
        if not drawn:
            message='NOT_RUN: required data are not available at this stage'
            if name=='screen_jaccard_vs_alpha_tolerance' and len(audit):
                message='HARD_CASE has fixed support; dense support audits are in validation'
            ax.text(.5,.5,message,ha='center',va='center',wrap=True,transform=ax.transAxes)
        ax.set_title(name.replace('_',' ')+' | '+pilot.status)
        handles,_=ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(pilot.root/'plots'/(name+'.png'),dpi=140)
        plt.close(fig)


def finish(pilot):
    pilot.save()
    figures(pilot)
    validated=pilot.status.endswith('_VALIDATED')
    proposal=dict(validated=validated,production_resume_authorized=False,full_38A_ablation_started=False,
        frozen_statistical_configuration=pilot.config['scientific_configuration'],
        parent_configuration_digest=pilot.config['parent_configuration_digest'],
        selected_protocol=pilot.selected if validated else None,
        candidate_protocol_for_audit=pilot.selected,parameter_tolerance=1e-4,likelihood_tolerance=1e-6,
        alpha_tolerance=pilot.flags.get('selected_alpha_tolerance'),checkpoint_every_iterations=10,
        maximum_outer_iterations=1200,inner_tolerance=1e-5,objective_relative_allowance=1e-10,
        workers=1,inner_threads=1,rank_patience_20_production_enabled=False,
        resource_sample_interval=5,heartbeat_interval=60,local_cache_required=True,
        source_configuration_digest=pilot.digest,require_new_production_lineage=True,
        note='A validated proposal does not edit or resume the frozen, terminal 38A run.')
    atomic_json(proposal,pilot.root/'recommended_38A_restart_config.json')
    atomic_json(dict(primary_status=pilot.status,reason=pilot.reason,flags=pilot.flags,
        convergence_optimization_validated=validated),pilot.root/'decision_summary.json')
    lines=['# Experiment 38A-OPT',f'Status: {pilot.status}',
        f'Output directory: {pilot.root}',f'Local working directory: {pilot.cache}',
        'Only this optimization pilot is executed. The historical 38A ablation remains untouched.',
        '\nA. What prevented convergence?',
        'The saved 38A alpha statistic is an aggregate relative L2 norm. Per-group maxima, quantiles and squared-step contributions are diagnostics, not a redefinition of that gate.']
    alpha=pilot.tables['alpha_convergence_diagnostics']
    if alpha:
        last=next((r for r in alpha if r['optimizer']=='HISTORICAL_HARD_CASE'),alpha[-1])
        lines.append(f'Last recorded optimizer: {last["optimizer"]}; group {last["offending_group"]}; '
            f'top-one squared-step contribution {last["top1_fraction_of_squared_alpha_step"]:.6g}; '
            f'top-five contribution {last["top5_fraction_of_squared_alpha_step"]:.6g}.')
        lines.append(f'Per-group relative changes: median {last["alpha_change_median"]:.6g}, '
            f'q90 {last["alpha_change_q90"]:.6g}, q95 {last["alpha_change_q95"]:.6g}, '
            f'q99 {last["alpha_change_q99"]:.6g}, max {last["alpha_change_max"]:.6g}. '
            'The largest relative-change group and largest absolute squared-step contributor need not coincide.')
    else:
        lines.append('Tail attribution NOT_RUN.')
    lines.extend(['\nB. Was the original alpha threshold necessary?',
        'Largest safe audited threshold: '+str(pilot.flags.get('selected_alpha_tolerance','NOT_RUN')),
        'The threshold is selected only by the fixed equivalence tests, never by runtime alone.',
        '\nC. Does ranking stabilize earlier?',
        'See alpha_rank_stability.csv and the independently evaluated ALPHA_RANK_PATIENCE_20 case. '
        'Fixed-support GP ranks are descriptive; dense support equivalence is required.',
        '\nD/E. Inner CM efficiency and equivalence',
        'See inner_cm_comparison.csv for measured Kalman/RTS counts, numerical time, actual wall time and every equivalence test. '
        'INNER1 costs join the replay and the single reference continuation across an independently bitwise-verified state.',
        '\nF. Are warm starts safe?',str(pilot.flags.get('warm_starts_validated','NOT_RUN')),
        'The C10 and C01 HARD/G2 comparisons preserve the exact committed supports. Upstream warm-HARD cost is included before claiming a pipeline gain.',
        '\nG. Checkpoint and I/O overhead',
        'See io_overhead_comparison.csv. Actual process time includes startup, profiling, serialization and durable copies; numerical time excludes checkpoint callbacks. '
        'Historical Drive-attributable overhead cannot be isolated causally from these observational timings. High-frequency writes use the OS-local cache.',
        '\nH. Was SQUAREM necessary?',json.dumps(pilot.flags.get('squarem_activation',{'status':'NOT_RUN'})),
        'Norm-ratio log-alpha extrapolation follows [Du and Varadhan](https://arxiv.org/html/1810.11163). '
        'Every accepted proposal must pass the frozen conditional-objective and stability safeguards.',
        '\nI. Exact restart configuration',
        'recommended_38A_restart_config.json is a gated proposal. A full production restart is not launched by this pilot.',
        '\nReference status: '+str(pilot.flags.get('reference_status','NOT_RUN')),
        '\nDecision flags: '+json.dumps(pilot.flags,sort_keys=True)])
    for row in pilot.tables['inner_cm_comparison']:
        lines.append(f'{row["optimizer"]}: {row.get("kalman_calls","NOT_RUN")} Kalman/RTS calls; '
            f'numerical seconds {row.get("numerical_fit_wall_seconds","NOT_RUN")}; '
            f'call ratio {row.get("smoother_call_reduction","baseline")}; '
            f'wall speedup {row.get("numerical_wall_speedup","baseline")}; '
            f'equivalent {row.get("scientifically_equivalent",False)}; '
            f'D_A {row.get("D_A","NOT_RUN")}, D_B {row.get("D_B","NOT_RUN")}, D_Q {row.get("D_Q","NOT_RUN")}.')
    for row in pilot.tables['io_overhead_comparison']:
        lines.append(f'I/O {row["optimizer"]}: checkpoint seconds {row.get("checkpoint_seconds","NOT_RUN")}; '
            f'telemetry seconds {row.get("telemetry_seconds","NOT_RUN")}; '
            f'operational overhead fraction {row.get("operational_overhead_fraction","NOT_RUN")}.')
    dense=pilot.jobs.get('OPT38A_C_ESTIMATED_Q_DENSE')
    if dense:
        rows=dense['model'].history_
        first_rank=next((r['iteration'] for r in rows if r.get('alpha_rank_membership_patience',0)>=20),'not reached')
        tau=pilot.flags.get('selected_alpha_tolerance',1e-4)
        first_alpha=next((r['iteration'] for r in rows if r['alpha_relative_change']<tau),'not reached')
        lines.append(f'Dense candidate first 20-observation rank plateau: iteration {first_rank}; '
            f'first aggregate alpha threshold crossing: iteration {first_alpha}. '
            'These are first crossings; subsequent rank changes remain visible in the traces.')
    if pilot.reason:
        lines.append('\nStop reason: '+pilot.reason)
    if validated:
        lines.append('\nExperiment 38A-OPT validates a computationally accelerated convergence protocol for Experiment 38A that preserves the frozen statistical model and its scientific outputs while reducing unnecessary Kalman/RTS passes caused by slowly settling ARD precisions.')
    (pilot.root/'execution_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    noninterference(pilot.root)
    atomic_json(dict(passed=True,historical_38A_unchanged=True),pilot.root/'historical_noninterference.json')
    paths=[p for p in pilot.root.rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.md','.png') and
        not p.is_relative_to(pilot.root/'checkpoints') and not p.is_relative_to(pilot.root/'logs') and
        p.name not in ('output_integrity.json','_COMPLETED.json','terminal_status.json')]
    atomic_json(dict(passed=True,configuration_digest=pilot.digest,files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),
        pilot.root/'output_integrity.json')
