"""Subtractive dither: rounding whose errors do not depend on the data.

A value v is stored as z = round(v / step + u) and read as (z - u) * step, where u is uniform on (-1/2, 1/2) and
known to the reader. The error is then uniform on (-step/2, step/2) and independent of v (Schuchman, 1964).

u is a function of the cell's key and the position of the voxel in the crop, so master and compact files agree.
Only 32-bit integer operations are used, which the R and Julia readers can repeat exactly.
"""
import hashlib

import numpy as np


def key_for(*parts):
    """Two 32-bit numbers from a cell's identity. The same source always gives the same file."""
    digest = hashlib.sha256("\0".join(parts).encode()).digest()
    return int.from_bytes(digest[:4], "little"), int.from_bytes(digest[4:8], "little")


def mix(x):
    """A 32-bit integer hash (triple32, C. Wellons)."""
    x = x ^ (x >> np.uint32(17))
    x = x * np.uint32(0xED5AD4BB)
    x = x ^ (x >> np.uint32(11))
    x = x * np.uint32(0xAC4C1B51)
    x = x ^ (x >> np.uint32(15))
    x = x * np.uint32(0x31848BAB)
    return x ^ (x >> np.uint32(14))


def uniform(key, position):
    """u for voxels at these flat positions (0-based, X fastest)."""
    x = np.asarray(position).astype("u4")
    return (mix(mix(x ^ np.uint32(key[0])) ^ np.uint32(key[1])).astype("f8") + 0.5) / 2**32 - 0.5


def quantize(values, step, key=None, position=None):
    u = 0.0 if key is None else uniform(key, position)
    return np.rint(np.asarray(values, "f8") / step + u)


def restore(z, step, key=None, position=None):
    u = 0.0 if key is None else uniform(key, position)
    return (np.asarray(z, "f8") - u) * step
