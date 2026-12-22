"""38T basin plots: only verified stationary points establish branch geometry."""
from src.utils.bas38_environment import configure
configure()
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(root,tables,decision,references):
    root=Path(root)/'plots';root.mkdir(parents=True,exist_ok=True)
    def finish(fig,ax,filename,title,available):
        ax.set_title(title);ax.grid(alpha=.2)
        if not available:ax.text(.5,.5,'UNASSESSED: stationary comparisons unavailable',ha='center',va='center',transform=ax.transAxes,wrap=True)
        fig.tight_layout();pending=root/(filename+'.pending');fig.savefig(pending,format='png',dpi=150);plt.close(fig);pending.replace(root/filename)
    fig,ax=plt.subplots(figsize=(8,5));available=False
    for branch in ('HIGH','LOW'):
        rows=sorted([r for r in tables['branch_likelihoods'] if r['branch']==branch and r['stationary']],key=lambda r:r['alpha'])
        if rows:
            ax.plot([r['alpha'] for r in rows],[r['observed_loglik'] for r in rows],'o-',label=branch+' ancestry');available=True
    if available:ax.legend()
    ax.set(xlabel='alpha',ylabel='Aligned observed log likelihood')
    finish(fig,ax,'basin_likelihood_vs_alpha.png','Stationary branch likelihoods',available)
    for filename,column,title in [('basin_gap_vs_alpha.png','signed_gap','Signed high-minus-low basin gap'),
        ('parameter_distance_vs_alpha.png','D_theta','Canonical parameter distance'),('A_distance_vs_alpha.png','D_A','Recurrent coefficient distance'),
        ('B_distance_vs_alpha.png','D_B','Physical external-input distance'),('Q_distance_vs_alpha.png','D_Q','Diagonal process-noise distance')]:
        fig,ax=plt.subplots(figsize=(8,5));rows=[r for r in tables['basin_gap_by_alpha'] if r['available']]
        if rows:ax.plot([r['alpha'] for r in rows],[r[column] for r in rows],'o-')
        if column=='signed_gap':
            ax.axhline(2,color='red',linestyle='--');ax.axhline(-2,color='red',linestyle='--')
        ax.set(xlabel='alpha',ylabel=column)
        finish(fig,ax,filename,title,bool(rows))
    fig,ax=plt.subplots(figsize=(8,5));labels=[];values=[]
    imported=references.get(('HIGH',1.))
    if imported:labels.append('Imported high');values.append(imported['summary']['observed_loglik'])
    for row in tables['branch_likelihoods']:
        if row['alpha']==1. and row['stationary']:labels.append('Continued '+row['branch'].lower());values.append(row['observed_loglik'])
    direct=tables['alpha1_direct_S0_summary'][0]
    if direct['stationary']:labels.append('Direct S0');values.append(direct['observed_loglik'])
    if values:ax.plot(labels,values,'o');ax.tick_params(axis='x',rotation=15)
    ax.set(ylabel='Aligned observed log likelihood')
    finish(fig,ax,'alpha1_direct_vs_continuation.png','Stationary alpha=1 solutions',bool(values))
    fig,ax=plt.subplots(figsize=(10,5));rows=tables['branch_stationarity']
    if rows:
        ax.bar(range(len(rows)),[r['charged_evaluations'] for r in rows],color=['steelblue' if r['stationary'] else 'orange' for r in rows])
        ax.set_xticks(range(len(rows)),[f"{r['branch']} {r['alpha']:g}\n{r['kind']}" for r in rows],rotation=70,fontsize=7)
    ax.set(ylabel='Charged evaluations (orange: not stationary)')
    finish(fig,ax,'branch_convergence_summary.png','All continuation attempts, including midpoint retries',bool(rows))
