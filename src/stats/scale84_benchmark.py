"""Verified untouched 37G confirmation benchmark, with the supplied precision."""
import pandas as pd
from src.stats.scale84_support import PARENT,atomic_json

BENCHMARK={"global_correlation":.9611252266,"median_source_correlation":.9424819641,"q10_source_correlation":.7926997313,
    "minimum_source_correlation":.6803643897,"smoothed_state_MSE":.3855943953,"A_relative_frobenius_error":.7009173041,
    "active_RMSE":.0493267266,"zero_RMSE":.0122142226,"active_edge_lag_vector_RMSE":.1102979137,"active_lag_shape_error":.4706167341,
    "A_ROC_AUC":.9211822261,"A_norm_AUPRC":.7326447812,"A_norm_TPR":.7719298246,"A_precision":.5938127231,
    "active_spectral_gc_NRMSE":.6185122562,"integrated_gc_RMSE":.0886415491,"peak_gc_RMSE":.1269054047,
    "mean_curve_correlation":.9155368958,"mean_peak_frequency_error":.1514595712,
    "GC_ROC_AUC":.9183959437,"GC_AUPRC":.7168544914,"GC_TPR":.7485380117,"GC_precision":.5665959902}
LOWER={"smoothed_state_MSE","A_relative_frobenius_error","active_RMSE","zero_RMSE","active_edge_lag_vector_RMSE",
       "active_lag_shape_error","active_spectral_gc_NRMSE","integrated_gc_RMSE","peak_gc_RMSE","mean_peak_frequency_error"}


def load_benchmark(root):
    folder=PARENT/"phase_2_confirmation"
    actual={}
    for file,columns in (("latent_recovery",{k:k for k in list(BENCHMARK)[:5]}),
        ("A_recovery",{k:k for k in ("A_relative_frobenius_error","active_RMSE","zero_RMSE","active_edge_lag_vector_RMSE","active_lag_shape_error")}),
        ("network_ranking_A_norm",{"A_ROC_AUC":"ROC_AUC","A_norm_AUPRC":"AUPRC","A_norm_TPR":"TPR_at_empirical_FPR_le_0p05","A_precision":"precision_at_empirical_FPR_le_0p05"}),
        ("spectral_gc",{k:k for k in ("active_spectral_gc_NRMSE","integrated_gc_RMSE","peak_gc_RMSE","mean_curve_correlation","mean_peak_frequency_error")}),
        ("network_ranking_GC",{"GC_ROC_AUC":"ROC_AUC","GC_AUPRC":"AUPRC","GC_TPR":"TPR_at_empirical_FPR_le_0p05","GC_precision":"precision_at_empirical_FPR_le_0p05"})):
        frame=pd.read_csv(folder/(file+".csv"))
        rows=frame[frame.method=="WINNING-KERNEL-HYBRID"]
        if len(rows)!=9:
            raise ValueError("37G absolute benchmark requires all nine confirmation datasets")
        actual.update({key:float(rows[column].mean()) for key,column in columns.items()})
    if any(abs(actual[k]-value)>1e-8 for k,value in BENCHMARK.items()):
        raise ValueError("The supplied 37G absolute benchmark does not match its saved confirmation tables")
    atomic_json({"supplied_37G_benchmark":BENCHMARK,"verified_full_precision_37G_benchmark":actual,
        "source":"37G untouched confirmation, WINNING-KERNEL-HYBRID, all nine datasets"},root/"historical_reference_metrics.json")
    return actual


def flat_metrics(evaluation):
    result={**evaluation["latent"],**evaluation["A_recovery"],**evaluation["spectral"]}
    for prefix,key in (("A","ranking_A"),("GC","gc_ranking")):
        row=evaluation[key]
        result.update({prefix+"_ROC_AUC":row["ROC_AUC"],("A_norm_AUPRC" if prefix=="A" else "GC_AUPRC"):row["AUPRC"],
            ("A_norm_TPR" if prefix=="A" else "GC_TPR"):row["TPR_at_empirical_FPR_le_0p05"],prefix+"_precision":row["precision_at_empirical_FPR_le_0p05"]})
    return {key:result[key] for key in BENCHMARK}
