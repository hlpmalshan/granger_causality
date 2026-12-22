"""37K reuses profiling while safety sampling runs in the worker supervisor."""
from src.utils.prod84_monitor import ProductionMonitor


def fresh_tree_rss(process):
    """Fresh lightweight reading, independent of CSV/GPU/heartbeat telemetry.

    Errors propagate: loss of safety measurement remains a real stop condition.
    The exited worker is handled by the caller, never by substituting zero RSS.
    """
    import psutil
    processes = [process, *process.children(recursive=True)]
    total = 0
    for item in processes:
        try:
            total += item.memory_info().rss
        except psutil.NoSuchProcess:
            if item.pid == process.pid:
                raise
    return total
