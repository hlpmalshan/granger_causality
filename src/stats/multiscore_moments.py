"""One final-IND moment reconstruction; never performs a regression update."""
import copy
import time
import numpy as np
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.multiscore_screens import score_values
from src.stats.multiscore_support import unit, file_hash
from src.utils.edge_uq_experiment_support import peak_ram_bytes


def final_moments(selector):
    fit,data=selector["fit"],selector["data"]
    anchor=array_hash(fit["A"])
    saved=fit.get("final_sufficient_statistics")
    if saved is not None and saved.get("anchor_A_SHA256")==anchor:
        return {"S_zz":saved["S_zz"],"S_zx":saved["S_zx"],"anchor_A_SHA256":anchor,
            "moment_reconstruction_required":False,"additional_smoother_passes":0,"wall_seconds":0.,"CPU_seconds":0.}
    model=copy.deepcopy(fit["model"])
    before=getattr(model,"actual_smoother_calls_",0)
    old_history=copy.deepcopy(model.history_)
    wall,cpu=time.perf_counter(),time.process_time()
    # Checkpoint serialization excludes transient smoother caches. Force one
    # reconstruction at final A, never the pre-update moments of the last loop.
    model._smooth_cache_result=None
    smooth=model.smooth(data["y"],data["u"],fit["A"])
    stats=model._compute_posterior_sufficient_statistics(smooth,data["u"])
    passes=model.actual_smoother_calls_-before
    if passes!=1 or model.history_!=old_history or not np.array_equal(np.asarray(model.A_mean_matrices_),fit["A"]):
        raise RuntimeError("Final moment reconstruction changed the IND fit or exceeded one smoother pass")
    return {"S_zz":stats["S_zz"],"S_zx":stats["S_zx"],"anchor_A_SHA256":anchor,
        "moment_reconstruction_required":True,"additional_smoother_passes":passes,
        "wall_seconds":time.perf_counter()-wall,"CPU_seconds":time.process_time()-cpu,"peak_RAM_bytes":peak_ram_bytes()}


def prepare_scores(root,digest,network,rep,selector,progress,prefix="DEV"):
    name=f"{prefix}_moments_{network}_{rep}"
    progress.set(f"{prefix} {network} r{rep+1}: final IND moments")
    moments=unit(root,digest,name,lambda:final_moments(selector))
    if moments["anchor_A_SHA256"]!=array_hash(selector["fit"]["A"]):
        raise ValueError("Final moment anchor mismatch")
    scores=unit(root,digest,f"{prefix}_scores_{network}_{rep}",lambda:score_values(
        selector["fit"]["alpha_mean"],selector["fit"]["A"],moments["S_zz"],moments["S_zx"]))
    audit={"network":network,"replicate":rep,**{k:v for k,v in moments.items() if k not in ("S_zz","S_zx")},
        "moment_artifact_SHA256":file_hash(root/"artifacts"/(name+".pkl")),
        "source_fit_SHA256":selector.get("audit",{}).get("fit_SHA256"),"eigen_fallback_groups":scores["eigen_fallback_groups"],
        "new_iterative_fits":0,"new_spectral_GC_calls":0}
    return scores,audit
