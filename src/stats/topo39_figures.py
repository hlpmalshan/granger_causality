"""39A plots: same-alpha clusters are shown separately without invented links."""
from src.utils.topo39_environment import configure
configure()
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(root,tables,result):
    root=Path(root)/'plots';root.mkdir(parents=True,exist_ok=True)
    def finish(fig,ax,file,title,available):
        ax.set_title(title);ax.grid(alpha=.2)
        if not available:ax.text(.5,.5,'UNASSESSED: required stationary points unavailable',ha='center',va='center',transform=ax.transAxes,wrap=True)
        fig.tight_layout();tmp=root/(file+'.pending');fig.savefig(tmp,format='png',dpi=150);plt.close(fig);tmp.replace(root/file)
    clusters=result['clusters'];catalog=result['catalog']
    fig,ax=plt.subplots(figsize=(9,5))
    for c in clusters:ax.scatter([c['alpha']],[c['likelihood_max']],s=40,marker='o' if c['highest_likelihood_cluster'] else 'x')
    ax.set(xlabel='alpha',ylabel='Aligned observed likelihood')
    finish(fig,ax,'stationary_likelihoods_vs_alpha.png','Every stationary cluster (points are not joined across clusters)',bool(clusters))
    for file,sources,title in [('high_forward_backward_likelihood.png',['HIGH_FORWARD','HIGH_BACKWARD'],'Independent high continuations'),
        ('high_vs_low_vs_directS0_branches.png',['HIGH_FORWARD','HIGH_BACKWARD','LOW_38T','DIRECT_S0_BRANCH','DIRECT_IMPORTED'],'Stationary solutions by lineage'),
        ('local_truth_high_branch_likelihood.png',['LOCAL_TRUTH_LOWER','LOCAL_TRUTH_UPPER'],'Local outward and return stationary solutions')]:
        fig,ax=plt.subplots(figsize=(9,5));shown=False
        for source in sources:
            for phase in sorted({r['phase'] for r in catalog if r['source']==source}):
                rows=[r for r in catalog if r['source']==source and r['phase']==phase]
                if rows:ax.scatter([r['alpha'] for r in rows],[r['observed_loglik'] for r in rows],label=source+' '+phase,s=30);shown=True
        if shown:ax.legend(fontsize=7)
        ax.set(xlabel='alpha',ylabel='Aligned observed likelihood');finish(fig,ax,file,title,shown)
    for file,rows,title in [('high_forward_backward_distance.png',result['overlap'],'High forward/backward canonical distance'),
        ('local_truth_high_branch_distance.png',result['closures'],'Local outward/return canonical distance')]:
        fig,ax=plt.subplots(figsize=(8,5))
        if rows:ax.scatter([r['alpha'] for r in rows],[r['D_theta'] for r in rows])
        ax.axhline(1e-3,color='red',linestyle='--');ax.set(xlabel='alpha',ylabel='D_theta')
        finish(fig,ax,file,title,bool(rows))
    fig,ax=plt.subplots(figsize=(8,5));counts=result['decision']['number_of_clusters_by_alpha']
    if counts:ax.scatter([float(a) for a in counts],list(counts.values()))
    ax.set(xlabel='alpha',ylabel='Number of stationary clusters');finish(fig,ax,'stationary_cluster_count_vs_alpha.png','Mapped stationary cluster counts',bool(counts))
    fig,ax=plt.subplots(figsize=(8,5));rows=[r for r in result['pairs'] if not r['same_solution']]
    for block in ('D_A','D_B','D_Q'):
        if rows:ax.scatter([r['alpha'] for r in rows],[r[block] for r in rows],label=block,s=15)
    if rows:ax.legend()
    ax.set(xlabel='alpha',ylabel='Normalized block distance');finish(fig,ax,'parameter_block_distance_vs_alpha.png','Between-cluster parameter distances (descriptive)',bool(rows))
    fig,ax=plt.subplots(figsize=(9,5));rows=tables['adaptive_step_log']
    if rows:ax.scatter(range(1,len(rows)+1),[r['step_size'] for r in rows],c=['steelblue' if r['stationary'] else 'orange' for r in rows])
    ax.set(xlabel='Corrector attempt',ylabel='Absolute alpha step');finish(fig,ax,'adaptive_step_size_history.png','Requested and adaptive steps; orange = nonstationary',bool(rows))
