"""Public API surface of apantias.

Imports the user-facing subpackages so ``import apantias`` exposes them all,
and re-exports them via ``__all__`` (``from apantias import *``). Reads the
installed package version from import metadata (falls back to
``0.0.0+unknown`` when the package is not installed).
"""

import importlib.metadata
import logging
import multiprocessing
import sys

from . import fitting, inspect, pipelines, plot, preflight, processing, runtime, settings, storage

# Set up logging for interactive environments (Jupyter)
_logger = logging.getLogger(__name__)
if not _logger.handlers:
    handler = logging.StreamHandler(sys.stdout)  # ← explicitly use stdout
    handler.setFormatter(logging.Formatter("%(name)s - %(levelname)s: %(message)s"))
    _logger.addHandler(handler)
    _logger.setLevel(logging.DEBUG)

try:
    __version__ = importlib.metadata.version("apantias")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0+unknown"
__author__ = "Florian Heinrich"
__credits__ = "HEPHY Vienna"
# controls what is imported by "from apantias import *"
__all__: list[str] = [
    "fitting",
    "inspect",
    "pipelines",
    "plot",
    "preflight",
    "processing",
    "runtime",
    "settings",
    "storage",
]


# multiprocessing.current_process().name is 'MainProcess' in the parent Jupyter kernel.
# Dask's LocalCluster spawns workers via multiprocessing, where the name becomes
# something like 'ForkProcess-1', 'SpawnPoolWorker-2', etc.
if multiprocessing.current_process().name == "MainProcess":
    print(f"APANTIAS version {__version__} loaded.")
