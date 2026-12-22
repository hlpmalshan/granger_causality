"""Ten standalone 38P figures with explicit unavailable-result placeholders."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(root,tables,decision,profiles):
    folder=Path(root)/'plots';folder.mkdir(parents=True,exist_ok=True)
    def finish(fig,name):
        fig.tight_layout();temporary=folder/(name+'.pending');fig.savefig(temporary,format='png',dpi=150);temporary.replace(folder/name);plt.close(fig)
    def empty(ax,text='Not available: required scientific gate has not passed'):
        ax.text(.5,.5,text,transform=ax.transAxes,ha='center',va='center',wrap=True)
    trace=tables['acceleration_trace']
    for file,key,ylabel in [('anderson_vs_ordinary_residual.png','ordinary_residual','Ordinary-map residual at Anderson iterates'),
                             ('anderson_likelihood_trace.png','observed_loglik','Observed log likelihood')]:
        fig,ax=plt.subplots(figsize=(10,6))
        for alpha in (0.,1.):
            for start in ('S2_TRUTH','S0_IND'):
                rows=[r for r in trace if r['alpha']==alpha and r['start_label']==start]
                if rows:ax.plot([r['evaluation_budget_used'] for r in rows],[r[key] for r in rows],label=f'{alpha:g}/{start}')
        if trace:ax.legend()
        else:empty(ax)
        if key=='ordinary_residual':ax.set_yscale('log');ax.axhline(1e-5,ls='--',color='0.5')
        ax.set(xlabel='Charged map/proposal evaluations',ylabel=ylabel)
        if key=='ordinary_residual':ax.set_title('No stationary ordinary-only comparator: speedup unassessed')
        finish(fig,file)
    fig,ax=plt.subplots(figsize=(8,7));theta=np.linspace(0,2*np.pi,200);ax.plot(np.cos(theta),np.sin(theta),':',color='0.5')
    modes=tables['dominant_eigenvalues']
    for alpha in (0.,1.):
        rows=[r for r in modes if r['alpha']==alpha and r['reference_label']=='FINAL' and r['validated']]
        if rows:ax.scatter([r['eigenvalue_real'] for r in rows],[r['eigenvalue_imag'] for r in rows],label=f'alpha={alpha:g}')
    if modes:ax.legend()
    else:empty(ax)
    ax.set(xlabel='Real eigenvalue',ylabel='Imaginary eigenvalue',title='Current-map spectrum (partial spectra remain provisional)');finish(fig,'em_dominant_eigenvalues.png')
    groups=('target_A','other_A','target_B','other_B','Q')
    for file,is_response in [('em_slow_mode_block_energy.png',False),('profile_response_block_energy.png',True)]:
        fig,ax=plt.subplots(figsize=(10,6));rows=[]
        if is_response:
            rows=[dict(p['item'],**p['levels'][-1]['energy']) for p in profiles.values() if p['levels'][-1].get('energy')]
        else:rows=[r for r in tables['slow_mode_block_energy'] if r['mode']==0 and r['reference_label']=='FINAL']
        if rows:
            bottom=np.zeros(len(rows))
            for group in groups:
                values=np.array([r[group] for r in rows]);ax.bar(np.arange(len(rows)),values,bottom=bottom,label=group);bottom+=values
            ax.set_xticks(np.arange(len(rows)),[f"alpha={r['alpha']:g}" for r in rows]);ax.legend()
        else:empty(ax)
        ax.set(ylabel='Scaled block energy',ylim=(0,1.05));finish(fig,file)
    fig,ax=plt.subplots(figsize=(10,6));rows=[r for r in tables['slow_mode_profile_overlap'] if not r.get('direction')]
    if rows:
        ax.bar(np.arange(len(rows)),[r['overlap'] for r in rows]);ax.set_xticks(np.arange(len(rows)),[f"{r['alpha']:g}/{r['mode']}" for r in rows],rotation=90)
    else:empty(ax)
    ax.axhline(.5,ls='--',color='0.5');ax.set(ylabel='Real-subspace overlap',ylim=(0,1.05));finish(fig,'slow_mode_vs_profile_response_overlap.png')
    fig,ax=plt.subplots(figsize=(9,6));rows=tables['profile_information_retention']
    if rows:
        x=np.arange(len(rows));ax.bar(x-.15,[r['complete_curvature'] for r in rows],.3,label='Complete')
        ax.bar(x+.15,[r['observed_curvature'] if r['reliable'] else np.nan for r in rows],.3,label='Observed reliable')
        ax.set_xticks(x,[f"alpha={r['alpha']:g}" for r in rows]);ax.legend()
    else:empty(ax)
    ax.set_ylabel('Local profile curvature');finish(fig,'complete_vs_observed_profile_curvature.png')
    fig,ax=plt.subplots(figsize=(9,6))
    if rows:ax.bar([str(r['alpha']) for r in rows],[r['ratio'] if r['reliable'] else np.nan for r in rows])
    else:empty(ax)
    ax.axhline(.1,color='0.5',ls='--');ax.axhline(.3,color='0.7',ls=':');ax.set(xlabel='Alpha',ylabel='Observed / complete profile information');finish(fig,'profile_information_retention.png')
    fig,ax=plt.subplots(figsize=(11,6));nested=tables['nested_nuisance_profile_information']
    for alpha in (0.,1.):
        selected=[r for r in nested if r['alpha']==alpha]
        if selected:ax.plot([r['level'] for r in selected],[r['curvature'] if r['reliable'] else np.nan for r in selected],'o-',label=f'Observed alpha={alpha:g}')
        complete=[r for r in tables['complete_profile_curvature'] if r['alpha']==alpha]
        if complete:ax.axhline(complete[0]['curvature'],ls='--',label=f'Complete alpha={alpha:g}')
    if not nested:empty(ax,'Nested observed information not available until reference and sensitivity gates pass')
    ax.set(xticks=range(6),xticklabels=['N0','N1','N2','N3','N4','N5'],ylabel='Reliable local profile curvature');ax.legend();finish(fig,'nested_nuisance_information_collapse.png')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for alpha,ax in zip((0.,1.),axes):
        selected=[r for r in tables['observed_profile_curvature'] if r['alpha']==alpha and r['level']==5 and r['reliable']]
        if selected:
            r=selected[1];ax.plot([alpha-r['delta'],alpha,alpha+r['delta']],
                [r['minus_loglik']-r['base_loglik'],0,r['plus_loglik']-r['base_loglik']],'o-')
        else:empty(ax,'No reliable full-L3 local profile')
        ax.set(title=f'alpha={alpha:g}',xlabel='Perturbed alpha',ylabel='Likelihood relative to reference')
    finish(fig,'alpha0_alpha1_local_profile_geometry.png')
