"""Read plain long tables: one row per voxel, one or many cells per CSV file."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .model import Cell


def read_table(path, x="x", y="y", z="z", values=("value",), channel=None, key=(), dtype="float64", step=None,
               spacing_zyx_um=(np.nan,) * 3, sep=",", name=None):
    """Yield one Cell per cell in the file.

    `key` lists the columns that identify a cell; without it the whole file is one cell, named after the file.
    `values` lists the intensity columns; `channel` names a column that separates channels instead.
    `dtype` is the exact storage type; `step` replaces it with rounding. Voxels absent from the table stay missing.
    The whole file is read into memory.
    """
    path, key, values = Path(path), list(key), list(values)
    if channel and len(values) != 1:
        raise ValueError("use either several value columns or one channel column")
    with path.open("rb") as h:
        digest = hashlib.file_digest(h, "sha256").hexdigest()
    t = pd.read_csv(path, sep=sep, dtype={k: str for k in key + ([channel] if channel else [])})
    wanted = [x, y, z, *values, *key, *([channel] if channel else [])]
    if missing := [c for c in wanted if c not in t]:
        raise ValueError(f"{path.name}: missing columns {missing}; found {list(t.columns)}")
    if extra := [c for c in t if c not in wanted]:
        raise ValueError(f"{path.name}: columns that would be lost: {extra}")
    if t.empty or t[wanted].isna().any().any():
        raise ValueError(f"{path.name}: empty table or missing values")
    for gid, g in t.groupby(key, sort=False) if key else [((), t)]:
        cid = "_".join([name or path.stem, *gid])
        axes = [g[c].to_numpy() for c in (z, y, x)]
        if any(not np.array_equal(a, np.rint(a)) for a in axes):
            raise ValueError(f"{cid}: coordinates must be voxel indices, not physical positions")
        axes = [a.astype("i8") for a in axes]
        origin = [int(a.min()) for a in axes]
        shape = tuple(int(a.max()) - o + 1 for a, o in zip(axes, origin))
        flat = np.ravel_multi_index([a - o for a, o in zip(axes, origin)], shape)
        parts = [(str(c), i, values[0]) for c, i in g.groupby(channel, sort=True).indices.items()] if channel \
            else [(v, slice(None), v) for v in values]
        images, support = {}, None
        for label, rows, column in parts:
            f, v = flat[rows], g[column].to_numpy()[rows]
            seen = np.zeros(np.prod(shape), bool)
            seen[f] = True
            if seen.sum() != len(f):
                raise ValueError(f"{cid}: repeated voxel; check the key and channel columns")
            if support is not None and not np.array_equal(seen, support):
                raise ValueError(f"{cid}: channels cover different voxels")
            support = seen
            stored = v.astype("f8" if step else dtype)
            if not np.array_equal(stored, v):
                raise ValueError(f"{cid}: values do not fit {dtype} exactly; choose another dtype or set a step")
            image = np.zeros(np.prod(shape), stored.dtype)
            image[f] = stored
            images[label] = image.reshape(shape)
        yield Cell(id=cid, images=images, support=support.reshape(shape), steps={k: step for k in images} if step else {},
                   spacing_zyx_um=tuple(spacing_zyx_um), origin_zyx=tuple(origin), source_sha256=digest)
