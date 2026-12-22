"""37A atomic I/O with bounded retries for transient Windows sharing locks."""
import time
from src.utils import edge_uq_experiment_support as historical


def _retry(function, *args, **kwargs):
    for attempt, delay in enumerate((0., .05, .1, .2, .4)):
        if delay:
            time.sleep(delay)
        try:
            return function(*args, **kwargs)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            print(f"37A atomic I/O: transient Windows sharing lock; retry {attempt+1}/4", flush=True)


def atomic_csv(*args, **kwargs):
    return _retry(historical.atomic_csv, *args, **kwargs)


def atomic_json(*args, **kwargs):
    return _retry(historical.atomic_json, *args, **kwargs)


def checkpoint_save(*args, **kwargs):
    return _retry(historical.checkpoint_save, *args, **kwargs)


checkpoint_load = historical.checkpoint_load
