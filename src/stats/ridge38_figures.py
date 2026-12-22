"""38N static scientific figures with explicit historical missing-data regions."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.stats.ridge38_support import panel,name


def render(root,history,curvature):
    folder=Path(root)/'plots';folder.mkdir(parents=True,exist_ok=True)
    grouped={name(i):[r for r in history if all(r[k]==i[k] for k in i)] for i in panel()}
    def title(item):
        return f"{item['edge_kind']} α={item['alpha']:g} {item['start_label']}"
    def finish(fig,filename):
        fig.tight_layout(); temporary=folder/(filename+'.pending')
        fig.savefig(temporary,format='png',dpi=140);temporary.replace(folder/filename);plt.close(fig)
    def missing(ax,rows):
        if not any(r['blockwise_metrics_available'] for r in rows):
            ax.text(.5,.5,'A/B/Q movement not saved for iterations 1–100',ha='center',va='center',transform=ax.transAxes,fontsize=8)
        else:
            ax.axvspan(0,100,color='0.9',alpha=.5)
    fig,axes=plt.subplots(8,2,figsize=(13,24),squeeze=False)
    for item,(left,right) in zip(panel(),axes):
        rows=grouped[name(item)]
        if not rows:continue
        x=[r['iteration'] for r in rows]; final=rows[-1]['observed_loglik']
        left.plot(x,[r['observed_loglik']-final for r in rows]);left.set_yscale('symlog',linthresh=1e-6)
        left.set(title=title(item),xlabel='Iteration',ylabel='ℓ(iteration) − ℓ(final)')
        for key in ('A','B','Q'):
            right.plot(x,[r[key+'_change_norm'] for r in rows],label=key)
        right.set_yscale('log');right.set(xlabel='Iteration',ylabel='Normalized block movement');right.legend();missing(right,rows)
    finish(fig,'likelihood_trace_all8.png')
    for filename,keys,ylabel in [
        ('relative_likelihood_increment_all8.png',['relative_delta_loglik'],'Relative likelihood increment'),
        ('parameter_movement_all8.png',['total_change_norm'],'Normalized total nuisance movement'),
        ('A_B_Q_movement_decomposition.png',['A_change_norm','B_change_norm','Q_change_norm'],'Normalized block movement')]:
        fig,axes=plt.subplots(4,2,figsize=(13,13))
        for item,ax in zip(panel(),axes.flat):
            rows=grouped[name(item)];x=[r['iteration'] for r in rows]
            for key in keys:
                ax.plot(x,[r[key] if r[key]>0 else np.nan for r in rows],label=key)
            ax.set_yscale('log');ax.set(title=title(item),xlabel='Iteration',ylabel=ylabel)
            if filename.startswith('relative'):
                ax.axhline(1e-7,ls='--',color='0.5')
            else:missing(ax,rows)
            if len(keys)>1:ax.legend(fontsize=7)
        finish(fig,filename)
    fig,axes=plt.subplots(4,2,figsize=(13,13))
    for item,ax in zip(panel(),axes.flat):
        rows=[r for r in grouped[name(item)] if r['blockwise_metrics_available']]
        if rows:
            ax.scatter([r['total_change_norm'] for r in rows],[abs(r['delta_loglik']) for r in rows],
                       c=[r['iteration'] for r in rows],s=9,cmap='viridis')
            ax.set_xscale('log');ax.set_yscale('log')
        else:missing(ax,rows)
        ax.set(title=title(item),xlabel='d_theta',ylabel='|Δ log-likelihood|')
    finish(fig,'likelihood_gain_per_parameter_movement.png')
    fig,axes=plt.subplots(4,2,figsize=(13,13))
    for item,ax in zip(panel(),axes.flat):
        rows=grouped[name(item)];x=[r['iteration'] for r in rows]
        ax.plot(x,[r['damping_factor'] for r in rows],label='Damping',color='C0');ax.set_ylim(0,1.05)
        right=ax.twinx();right.plot(x,[r['spectral_radius'] for r in rows],color='C1');right.axhline(.995,ls='--',color='C1')
        ax.set(title=title(item),xlabel='Iteration',ylabel='Damping factor');right.set_ylabel('Spectral radius')
    finish(fig,'damping_and_spectral_radius.png')
    for kind in ('MISSED','RETAINED'):
        for alpha in (0.,1.):
            fig,axes=plt.subplots(2,1,figsize=(10,7))
            items=[r for r in panel() if r['edge_kind']==kind and r['alpha']==alpha]
            allrows=[r for i in items for r in grouped[name(i)]]
            reference=max((r['observed_loglik'] for r in allrows),default=0.)
            for item in items:
                rows=grouped[name(item)];x=[r['iteration'] for r in rows]
                axes[0].plot(x,[r['observed_loglik']-reference for r in rows],label=item['start_label'])
                axes[1].plot(x,[r['total_change_norm'] for r in rows],label=item['start_label'])
            axes[0].set(title=f'{kind} alpha={alpha:g}: common likelihood reference',ylabel='ℓ − common maximum')
            axes[1].set(xlabel='Iteration',ylabel='d_theta');axes[1].set_yscale('log');missing(axes[1],allrows)
            for ax in axes:ax.legend()
            finish(fig,f'{kind.lower()}_alpha{int(alpha)}_start_comparison.png')
    fig,ax=plt.subplots(figsize=(11,6));valid=[r for r in curvature if r.get('valid')]
    if valid:
        x=np.arange(len(valid));ax.plot(x,[abs(r['drift_curvature']) for r in valid],'o',label='Drift')
        ax.plot(x,[abs(r['control_curvature']) for r in valid],'x',label='Control');ax.set_yscale('log');ax.legend()
        ax.set(xlabel='Trajectory / valid paired scale',ylabel='Absolute directional profile curvature')
    else:
        ax.text(.5,.5,'No confirmed plateau with valid probes; curvature remains gated',ha='center',va='center',transform=ax.transAxes)
    finish(fig,'directional_curvature_drift_vs_control.png')
