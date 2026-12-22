"""Missing LGC is explicit; retained previous diagnostics never affect gates."""
import numpy as np

LGC_COLUMNS=('LGC_AUPRC','LGC_AUROC','LGC_TPR_at_FPR_0p05','LGC_Precision_at_FPR_0p05',
    'LGC_active_mean','LGC_active_median','LGC_null_mean','LGC_null_median','LGC_null_q90',
    'LGC_null_q95','LGC_null_max','LGC_ACTIVE_NULL_MEDIAN_GAP','LGC_ACTIVE_NULL_MEAN_GAP',
    'LGC_vs_integrated_GC_Spearman','LGC_all_solver_converged')


def mark_skipped(result,previous=False):
    row=result['row']
    for name in LGC_COLUMNS:
        row.setdefault(name,np.nan)
    row['LGC_status']='PREVIOUS_DIAGNOSTIC_ONLY' if previous else 'SKIPPED_BY_USER'
    row['LGC_used_in_gates']=False
    for edge in result.get('edge_gc',[]):
        for name in ('LGC','LGC_raw','lgc_lambda','lgc_full_lambda_effective','lgc_reduced_lambda_effective',
                     'lgc_full_loss','lgc_reduced_loss','lgc_full_converged','lgc_reduced_converged',
                     'lgc_full_iterations','lgc_reduced_iterations'):
            edge.setdefault(name,np.nan)
        edge['LGC_status']=row['LGC_status']
    return result
