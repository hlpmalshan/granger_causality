"""Use the existing checksummed logical checkpoint protocol for HFD columns."""
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model


class EdgeState:
    def __init__(self,values):
        self.values=values
        self.history_=list(values)
        self.fit_wall_seconds_=self.fit_CPU_seconds_=0.


def column_cache(path,digest,on_column=None,base_cache=None):
    state=load_model(path,digest)
    values={} if state is None else state.values
    def cached(token,calculate):
        if token=='base' and base_cache is not None:
            return base_cache(token,calculate)
        if token not in values:
            values[token]=calculate()
            save_model(EdgeState(values),path,digest)
        if on_column:
            on_column(token)
        return values[token]
    return cached
