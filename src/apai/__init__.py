"""Adaptive poker AI research system."""

import os

# numpy's matrix products here are small: more BLAS threads do not make them faster, and on a
# busy machine they wait for each other (a multiway solve took 15 times as long). Set before
# numpy is first imported; an explicit setting wins.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


__version__ = "0.1.0"
