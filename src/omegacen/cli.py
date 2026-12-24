"""Command line: omegacen init | run | audit | info | extract | certify."""
import argparse
import sys
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import __version__
from . import certify
from .capsule import derive
from .model import SETTINGS
from .pipeline import audit, run_pipeline, upgrade
from .store import Master, Part

TEMPLATE = """# Omega Centauri pipeline. Paths are relative to this file.
[paths]
incoming = "incoming"                       # drop zips or capsule folders here
master = "packs/master"                     # complete files: the archive for all modelling
compact = "packs/compact"                   # light copies for modelling; "" to skip
ledger = "registry/lineage.jsonl"           # one line per cell or rejected input
catalog = "registry/master_catalog.csv"     # rebuilt after every run
annotations = ""                            # CSV with a capsule_id column, joined into the catalog

[run]
cells_per_file = 2000
workers = 1
exact = false                               # true keeps processed values bit for bit (master about twice as large)
dither = true                               # rounding errors independent of the image; needed for tight certificates
margin = 3                                  # pixels kept around the cell in compact files

# Rounding steps in counts, to replace the defaults of 1, 1, 2 and 1/16.
# [steps]
# donor = 1
# acceptor = 1
# reporter = 2
# actin = 0.0625

# Uncomment to accept plain long tables (one row per voxel) as well as capsules.
# [table]
# x = "x"
# y = "y"
# z = "z"
# values = ["value"]
# key = ["cell"]                            # columns that identify a cell; leave out for one cell per file
# dtype = "uint16"
"""


def _open(path):
    if Path(path).is_dir():
        return Master(path)
    return Part(path)


def extract(source, cell_id, out, table):
    if Path(cell_id).name != cell_id or cell_id in (".", ".."):
        raise ValueError(f"unsafe cell id: {cell_id!r}")
    out = Path(out) / cell_id
    out.mkdir(parents=True, exist_ok=False)
    with _open(source) as s:
        cell = s.read(cell_id)
    images = dict(cell.images)
    if SETTINGS in cell.documents:
        images.update(derive(cell))
    for name, data in cell.documents.items():
        target = (out / name).resolve()
        if out.resolve() not in target.parents:
            raise ValueError(f"unsafe document name: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if table:
        z, y, x = np.nonzero(cell.support)
        if SETTINGS not in cell.documents:  # a plain table gets its own coordinates back; capsules use crop coordinates
            z, y, x = (v + o for v, o in zip((z, y, x), cell.origin_zyx))
        cols = {"x": x, "y": y, "z": z, **{k: v[cell.support] for k, v in images.items()}}
        import pandas as pd
        pd.DataFrame(cols).to_csv(out / "voxels.csv", index=False, float_format="%.9g")
    else:
        np.savez_compressed(out / "arrays.npz", support=cell.support, **images, **{"mask_" + k: v for k, v in cell.masks.items()})
    print(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omegacen", description="Collapse per-voxel CSV tables of 3D cells into small, verified master files.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, text in (("init", "write a omegacen.toml to edit"), ("run", "process everything new in the incoming folder"),
                       ("audit", "check master files against the lineage"),
                       ("upgrade", "write master files of an earlier format again, from their sources")):
        sub.add_parser(name, help=text).add_argument("--config", type=Path, default=Path("omegacen.toml"))
    p = sub.add_parser("info", help="summarise a file or a master folder")
    p.add_argument("path", type=Path)
    p = sub.add_parser("extract", help="write one cell back to ordinary files")
    p.add_argument("path", type=Path)
    p.add_argument("cell")
    p.add_argument("out", type=Path)
    p.add_argument("--csv", action="store_true", help="long voxel table instead of arrays")
    p = sub.add_parser("certify", help="bound what rounding did to the mean of a channel or ratio, for every cell (CSV)")
    p.add_argument("path", type=Path)
    p.add_argument("expression", help="for example actin or acceptor/donor")
    p.add_argument("--region", default="cell")
    p.add_argument("--delta", type=float, default=1e-6, help="largest probability that all intervals do not hold together")
    sub.add_parser("readers", help="show where the R and Julia readers are installed")
    a = ap.parse_args(argv)
    try:
        if a.command == "init":
            with a.config.open("x", encoding="utf-8") as h:
                h.write(TEMPLATE)
            print(f"wrote {a.config}")
        elif a.command == "run":
            return int(run_pipeline(a.config)["rejected"] > 0)
        elif a.command == "audit":
            return int(audit(a.config) > 0)
        elif a.command == "upgrade":
            return int(upgrade(a.config)["kept"] > 0)
        elif a.command == "extract":
            extract(a.path, a.cell, a.out, a.csv)
        elif a.command == "certify":
            if not 0 <= a.delta < 1:
                raise ValueError("delta must be at least 0 and below 1")
            with _open(a.path) as s:
                print("cell,estimate,low,high,delta")
                names = [n.strip() for n in a.expression.split("/")]
                for c in s.ids:
                    i = certify.mean(s.read(c, images=names, documents=False), a.expression, a.region, a.delta / len(s.ids))
                    print(f"{c},{i.estimate:.9g},{i.low:.9g},{i.high:.9g},{i.delta:.3g}")
        elif a.command == "readers":
            print(files("omegacen") / "readers")
        else:
            with _open(a.path) as s:
                parts = s.parts if isinstance(s, Master) else [s]
                for p in parts:
                    size = p.path.stat().st_size
                    print(f"{p.path.name}  {p.profile}  {len(p.ids)} cells  {size / 1e6:.2f} MB  {size / len(p.ids) / 1e6:.2f} MB per cell"
                          f"  images: {', '.join(p.image_names)}  features: {len(p.feature_names)}")
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"omegacen: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
