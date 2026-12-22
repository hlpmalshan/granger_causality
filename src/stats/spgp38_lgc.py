"""Canonical LASSO solver and loss convention with identical q20 TRF columns."""
import numpy as np
from src.stats.lasso_gc_statistic import fit_standardized_lasso
from src.ssm.trfb38_basis import gaussian_basis,trf_features
from src.stats.gp_moment_meg_metrics import point_ranking


def evaluate(x,data,config,guard=None,target_cache=None,progress=None):
    x=np.asarray(x); m=x.shape[1]; p=5
    phi=trf_features(np.vstack((data['input_prehistory'],data['u'])),gaussian_basis())[-len(x):]
    history=np.hstack([x[p-k:len(x)-k] for k in range(1,p+1)])
    design=np.column_stack((history,phi[p:])); rows=[]; scores=np.full((m,m),np.nan)
    for target in range(m):
        if guard:
            guard()
        def calculate():
            response=x[p:,target]; full=fit_standardized_lasso(design,response,config['lgc_lambda_fraction']); result=[]
            for source in range(m):
                if source==target:
                    continue
                if guard:
                    guard()
                keep=np.ones(design.shape[1],bool); keep[np.arange(p)*m+source]=False
                reduced=fit_standardized_lasso(design[:,keep],response,config['lgc_lambda_fraction'])
                raw=float((reduced['loss']-full['loss'])/max(full['loss'],1e-15))
                result.append(dict(target=target,source=source,LGC=max(raw,0.),LGC_raw=raw,
                    lgc_lambda=config['lgc_lambda_fraction'],lgc_full_lambda_effective=full['lambda_effective'],
                    lgc_reduced_lambda_effective=reduced['lambda_effective'],lgc_full_loss=full['loss'],lgc_reduced_loss=reduced['loss'],
                    lgc_full_converged=full['converged'],lgc_reduced_converged=reduced['converged'],
                    lgc_full_iterations=full['iterations'],lgc_reduced_iterations=reduced['iterations']))
            return result
        block=calculate() if target_cache is None else target_cache(target,calculate)
        rows.extend(block)
        for r in block:
            scores[r['target'],r['source']]=r['LGC']
        if progress:
            progress(target+1,m)
    off=~np.eye(m,dtype=bool); truth=np.asarray(data['mask'],bool)&off
    ranking=point_ranking(truth[off],scores[off],{},'canonical clipped LASSO residual loss ratio')
    active,null=scores[truth],scores[off&~truth]
    row=dict(LGC_AUPRC=ranking['AUPRC'],LGC_AUROC=ranking['ROC_AUC'],
        LGC_TPR_at_FPR_0p05=ranking['TPR_at_empirical_FPR_le_0p05'],
        LGC_Precision_at_FPR_0p05=ranking['precision_at_empirical_FPR_le_0p05'],
        LGC_active_mean=float(active.mean()),LGC_active_median=float(np.median(active)),
        LGC_null_mean=float(null.mean()),LGC_null_median=float(np.median(null)),
        LGC_null_q90=float(np.quantile(null,.9)),LGC_null_q95=float(np.quantile(null,.95)),LGC_null_max=float(null.max()),
        LGC_ACTIVE_NULL_MEDIAN_GAP=float(np.median(active)-np.median(null)),LGC_ACTIVE_NULL_MEAN_GAP=float(active.mean()-null.mean()),
        LGC_all_solver_converged=all(r['lgc_full_converged'] and r['lgc_reduced_converged'] for r in rows))
    return dict(row=row,edges=rows,scores=scores)
