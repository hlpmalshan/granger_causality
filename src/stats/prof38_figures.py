"""Required 38R figures; unavailable results are explicitly labeled."""
from src.utils.prof38_environment import configure
configure()
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(root,tables,decision):
    root=Path(root)/'plots';root.mkdir(parents=True,exist_ok=True)
    def finish(fig,ax,file,title):
        ax.set_title(title);ax.grid(alpha=.2)
        if not ax.has_data():ax.text(.5,.5,'UNASSESSED — required fits/gates not complete',ha='center',va='center',transform=ax.transAxes,wrap=True)
        fig.tight_layout();temp=root/(file+'.pending');fig.savefig(temp,format='png',dpi=150);plt.close(fig);temp.replace(root/file)
    fig,ax=plt.subplots(figsize=(8,5))
    rows=tables['stationary_endpoint_trace']
    for label in ('S2_TRUTH','S0_IND'):
        for alpha in (0.,1.):
            selected=[r for r in rows if r['start_label']==label and r['alpha']==alpha]
            if selected:ax.plot([r['evaluation_budget_used'] for r in selected],[r['observed_loglik'] for r in selected],label=f'{label}, alpha={alpha:g}')
    if rows:ax.legend(fontsize=8)
    ax.set(xlabel='Charged evaluations',ylabel='Aligned observed log likelihood')
    finish(fig,ax,'aligned_endpoint_convergence.png','Aligned endpoint convergence')
    fig_all,ax_all=plt.subplots(figsize=(8,5))
    for level in range(4):
        fig,ax=plt.subplots(figsize=(7,4));rows=[r for r in tables['profile_points'] if r['level']==level and r['stationary']]
        rows.sort(key=lambda r:r['alpha'])
        if len(rows)>1:
            center=next(r['observed_loglik'] for r in rows if r['alpha']==1.)
            x=[r['alpha'] for r in rows];y=[r['observed_loglik']-center for r in rows]
            ax.plot(x,y,'o-');ax_all.plot(x,y,'o-',label=f'N{level}')
        ax.set(xlabel='alpha',ylabel='Log likelihood minus center')
        finish(fig,ax,f'aligned_profile_N{level}.png',f'N{level} stationary local profile')
    if ax_all.has_data():ax_all.legend()
    ax_all.set(xlabel='alpha',ylabel='Log likelihood minus center')
    finish(fig_all,ax_all,'all_profile_levels_overlay.png','Aligned local profiles: stationary points only')
    for file in ('curvature_by_nuisance_level.png','complete_vs_observed_curvature.png'):
        fig,ax=plt.subplots(figsize=(8,5));values=[];labels=[];colors=[]
        if decision['complete_curvature'] is not None:
            values.append(decision['complete_curvature']);labels.append('Complete' if decision['COMPLETE_CURVATURE_RELIABLE'] else 'Complete\nUnreliable');colors.append('black' if decision['COMPLETE_CURVATURE_RELIABLE'] else 'lightgray')
        for r in tables['complete_vs_observed_curvature']:
            if r['observed_curvature'] is not None:
                labels.append('N'+str(r['level'])+('' if r['CURVATURE_RELIABLE'] else '\nUnreliable'))
                values.append(r['observed_curvature']);colors.append('steelblue' if r['CURVATURE_RELIABLE'] else 'lightgray')
        ax.bar(labels,values,color=colors);ax.axhline(0,color='black',linewidth=.7)
        ax.set(ylabel='Local profile curvature (not Fisher information)')
        finish(fig,ax,file,'Curvature by nuisance level')
    fig,ax=plt.subplots(figsize=(6,4));ratio=decision['PROFILE_INFORMATION_RETENTION']
    if ratio is not None:
        ax.bar(['Full observed / complete'],[ratio],color='steelblue');ax.axhline(.1,color='red',linestyle='--',label='0.10');ax.axhline(.3,color='orange',linestyle='--',label='0.30');ax.legend()
    ax.set(ylabel='Profile information retention')
    finish(fig,ax,'information_retention.png','Reliable positive full-profile retention')
    fig,ax=plt.subplots(figsize=(7,4));rows=tables['compensator_rankings'][:10]
    if rows:ax.barh([r['edge'] for r in rows][::-1],[r['lag_vector_change'] for r in rows][::-1])
    ax.set(xlabel='Five-lag coefficient change norm (alpha 0.92 to 1.08)')
    finish(fig,ax,'top_recurrent_compensators.png','Top recurrent compensators (descriptive)')
