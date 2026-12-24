"""Omega Centauri: collapse per-voxel CSV tables of segmented 3D cells into small, verified HDF5 master files."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("omega-centauri")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0+unknown"

from . import certify  # noqa: E402
from .capsule import derive, read_capsule  # noqa: E402
from .model import Cell, compact  # noqa: E402
from .store import Master, Part, verify_cell, write_part  # noqa: E402
from .table import read_table  # noqa: E402

open_master = Master
__all__ = ["Cell", "Master", "Part", "certify", "compact", "derive", "open_master", "read_capsule", "read_table", "verify_cell", "write_part"]
