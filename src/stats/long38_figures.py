"""38O exported likelihood, movement and strictly validated endpoint figures."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.stats.long38_support import panel,MAJOR


def render(root,history,majors,finals,gaps,endpoints,decision):
    folder=Path(root)/'plots';folder.mkdir(parents=True,exist_ok=True)
    def selected(rows,item):return [r for r in rows if r['alpha']==item['alpha'] and r['start_label']==item['start_label']]
    def label(item):return f"alpha={item['alpha']:g} {item['start_label']}"
    def marks(ax):
        for iteration in MAJOR:ax.axvline(iteration,color='0.85',ls=':',lw=.7)
        ax.set_xlabel('Outer iteration');ax.set_xlim(300,1600)
    def finish(fig,file):
        fig.tight_layout();temp=folder/(file+'.pending');fig.savefig(temp,format='png',dpi=150);temp.replace(folder/file);plt.close(fig)
    for file,ylabel,kind in [('loglikelihood_trace_four_trajectories.png','Observed log likelihood','raw'),
        ('loglikelihood_relative_to_iteration300.png','Log likelihood gain from iteration 300','gain'),
        ('loglikelihood_increment_logscale.png','Absolute likelihood increment','increment'),
        ('Rloglik20_trace.png','R_loglik_20','R20')]:
        fig,ax=plt.subplots(figsize=(11,6))
        for item in panel():
            rows=selected(history,item);x=[r['iteration'] for r in rows]
            if kind=='raw':y=[r['observed_loglik'] for r in rows]
            elif kind=='gain':y=[r['observed_loglik']-r['iteration300_loglik'] for r in rows]
            elif kind=='increment':y=[abs(r['delta_loglik']) if r['delta_loglik']!=0 else np.nan for r in rows]
            else:y=[r['R_loglik_20'] if r['R_loglik_20']>0 else np.nan for r in rows]
            ax.plot(x,y,label=label(item))
            if rows and rows[-1]['original_strict_convergence']:ax.plot(x[-1],y[-1],'*',ms=11)
        if kind in ('increment','R20'):ax.set_yscale('log')
        if kind=='R20':ax.axhline(1e-6,color='0.4',ls='--',label='Diagnostic threshold')
        marks(ax);ax.set_ylabel(ylabel);ax.legend();finish(fig,file)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for item,ax in zip(panel(),axes.flat):
        rows=selected(history,item)
        for block in ('A','B','Q'):
            ax.plot([r['iteration'] for r in rows],[r[block+'_change'] if r[block+'_change']>0 else np.nan for r in rows],label=block)
        ax.set_yscale('log');marks(ax);ax.set(title=label(item),ylabel='Normalized block movement');ax.legend()
    finish(fig,'A_B_Q_movement_trace.png')
    fig,ax=plt.subplots(figsize=(11,6))
    for item in panel():
        rows=selected(majors,item)
        ax.plot([r['iteration'] for r in rows],[r['estimated_local_contraction_rho'] for r in rows],'o-',label=label(item))
    if not majors:ax.text(.5,.5,'No major continuation checkpoint reached yet',transform=ax.transAxes,ha='center')
    ax.axhline(1,color='0.4',ls='--');marks(ax);ax.set_ylabel('Estimated local contraction rho');ax.legend();finish(fig,'local_contraction_rho_trace.png')
    for alpha in (0.,1.):
        fig,ax=plt.subplots(figsize=(10,5));rows=[r for r in gaps if r['alpha']==alpha]
        ax.plot([r['iteration'] for r in rows],[r['delta_start'] for r in rows]);ax.axhline(2,color='0.5',ls='--');ax.axhline(-2,color='0.5',ls='--')
        marks(ax);ax.set(title=f'alpha={alpha:g}: common-iteration start gap',ylabel='loglik(S2) - loglik(S0)');finish(fig,f'start_gap_alpha{int(alpha)}.png')
        fig,axes=plt.subplots(2,1,figsize=(10,8))
        for item in [r for r in panel() if r['alpha']==alpha]:
            rows=selected(history,item);x=[r['iteration'] for r in rows]
            axes[0].plot(x,[r['observed_loglik'] for r in rows],label=item['start_label'])
            axes[1].plot(x,[r['historical_nuisance_relative_change'] for r in rows],label=item['start_label'])
            if rows and rows[-1]['original_strict_convergence']:axes[0].plot(x[-1],rows[-1]['observed_loglik'],'*',ms=11)
        axes[0].set_ylabel('Observed log likelihood');axes[1].set_ylabel('Original strict parameter-change measure');axes[1].set_yscale('log')
        axes[1].axhline(1e-6,color='0.4',ls='--')
        for ax in axes:marks(ax);ax.legend()
        finish(fig,f'alpha{int(alpha)}_start_convergence_comparison.png')
    fig,ax=plt.subplots(figsize=(8,5))
    if decision['both_endpoints_reliable']:
        ax.plot([r['alpha'] for r in endpoints],[r['best_validated_profile_likelihood'] for r in endpoints],'o-')
        ax.set(xlabel='Fixed edge alpha',ylabel='Best validated profile likelihood',xticks=[0,1],title=f"Delta L3 = {decision['delta_L3']:.6g}")
    else:
        ax.text(.5,.5,'Endpoint comparison unresolved\nBoth starts at both endpoints must strictly converge',ha='center',va='center',transform=ax.transAxes)
        ax.set_axis_off()
    finish(fig,'endpoint_profile_likelihood_comparison.png')
