"""Reuse atomic/checksummed writers with the existing Windows long-path spelling."""
from src.stats.gp_moment_meg_support import filesystem_path
from src.utils.qshrink38_io import unit as original_unit
from src.utils.brdg38_io import posterior_unit as original_posterior
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model


class PathState:
    def __init__(self,values,identity,pending_initials=None):
        self.values,self.identity=values,identity
        self.pending_initials=pending_initials or {}
        self.history_=list(values); self.fit_wall_seconds_=self.fit_CPU_seconds_=0.


def unit(root,digest,name,calculate=None):
    from src.stats.dntk38_resume import legacy_artifact
    legacy=legacy_artifact(root,digest,name)
    if legacy is not None:
        return original_unit(filesystem_path(root),legacy,name)
    return original_unit(filesystem_path(root),digest,name,calculate)


def posterior_unit(root,digest,name,calculate=None):
    return original_posterior(filesystem_path(root),digest,name,calculate)


def path_cache(root,digest,name,identity):
    # Separate tiny directories avoid scanning thousands of unrelated path
    # files when the historical writer retires its obsolete serialization.
    folder=filesystem_path(root)/'checkpoints'/name
    from src.stats.dntk38_resume import legacy_checkpoint,legacy_logical_name
    legacy=legacy_checkpoint(root,digest,name)
    path=folder/('resume_'+digest[:12]+'.pkl') if legacy else folder/'path.pkl'
    saved=load_model(path,digest)
    if saved is None and legacy is not None:
        saved=load_model(folder/legacy_logical_name(root,digest,name),legacy)
    if saved is not None and saved.identity!=identity:
        raise ValueError('Regularization-path checkpoint identity changed')
    values={} if saved is None else saved.values
    pending={} if saved is None else getattr(saved,'pending_initials',{})
    def cached(fraction,calculate):
        token=float(fraction).hex()
        if token not in values:
            values[token]=calculate(); save_model(PathState(values,identity,pending),path,digest)
        return values[token]
    def save_initial(fraction,record):
        pending[float(fraction).hex()]=record; save_model(PathState(values,identity,pending),path,digest)
    cached.initial_for=lambda fraction:pending.get(float(fraction).hex())
    cached.save_initial=save_initial
    return cached
