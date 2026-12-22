"""Deduplicate invariant NUTS metric buffers while preserving all state bits."""
from contextlib import contextmanager
from pathlib import Path
from src.ssm.gp_nonvar_active_nuts import static_metric, strip_static_metric, restore_static_metric
from src.stats.gp_nonvar_support import ROOT, file_hash
from src.utils.gp_nonvar_io import checkpoint_load, checkpoint_save


class FixedMetricCheckpoints:
    def __init__(self, artifact_directory=None):
        self.directory = Path(artifact_directory) if artifact_directory is not None else ROOT/"artifacts"
        self.cache = {}

    def _shared(self, path, digest):
        location = self.directory/(Path(path).stem+"_fixed_metric.pkl")
        key = (str(location), digest)
        if key not in self.cache:
            value = checkpoint_load(location, digest)
            if value is not None:
                self.cache[key] = (value, file_hash(location))
        return location, self.cache.get(key)

    def save(self, value, path, digest):
        if not isinstance(value, dict) or "nuts_state" not in value:
            return checkpoint_save(value, path, digest)
        location, shared = self._shared(path, digest)
        if shared is None:
            metric = static_metric(value["nuts_state"])
            checkpoint_save(metric, location, digest)
            shared = metric, file_hash(location)
            self.cache[(str(location), digest)] = shared
        metric, checksum = shared
        packed = {**value, "nuts_state": strip_static_metric(value["nuts_state"], metric),
                  "fixed_metric_SHA256": checksum}
        checkpoint_save(packed, path, digest)

    def load(self, path, digest):
        value = checkpoint_load(path, digest)
        if value is None or not isinstance(value, dict) or "nuts_state" not in value:
            return value
        if value["nuts_state"].adapt_state.inverse_mass_matrix is not None:
            return value
        _, shared = self._shared(path, digest)
        if shared is None or shared[1] != value["fixed_metric_SHA256"]:
            raise ValueError("NUTS fixed-metric checkpoint integrity failed")
        return {**value, "nuts_state": restore_static_metric(value["nuts_state"], shared[0])}


@contextmanager
def fixed_metric_checkpointing(module):
    """Apply storage deduplication within one isolated large-system job."""
    saved_load, saved_save = module.checkpoint_load, module.checkpoint_save
    codec = FixedMetricCheckpoints()
    module.checkpoint_load, module.checkpoint_save = codec.load, codec.save
    try:
        yield
    finally:
        module.checkpoint_load, module.checkpoint_save = saved_load, saved_save
