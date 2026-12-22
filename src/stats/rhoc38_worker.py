"""Use the unmodified 38B fit worker under a 38C-only filesystem context."""
from src.utils.rhoc38_environment import configure
configure()
from src.stats.trfb38_worker import worker
configure()

if __name__ == '__main__':
    import sys
    worker(sys.argv[1])
