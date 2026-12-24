"""Same error bound, different codecs: size, damage to region statistics, and what a reader can guarantee.

python benchmarks/compare_codecs.py CAPSULE     (needs: pip install hdf5plugin)
"""
import sys
import tempfile

import h5py
import hdf5plugin
import numpy as np

import omegacen as oc
from omegacen import certify as ct
from omegacen.dither import key_for, quantize, restore

c = oc.read_capsule(sys.argv[1], exact=True)
m = c.masks["cell"]
gzip = dict(compression="gzip", compression_opts=6, shuffle=True)


def stored(v, **kw):
    with tempfile.TemporaryDirectory() as t:
        with h5py.File(t + "/x.h5", "w") as h:
            h.create_dataset("v", data=v, chunks=v.shape, **kw)
        with h5py.File(t + "/x.h5") as h:  # reopened, so that the values really are decompressed
            return h["v"].id.get_storage_size(), h["v"][...]


print("channel  step  codec      bytes  mean error %  SD error %  reader's bound on mean %  largest error / step")
for name in ("donor", "reporter"):
    v = c.images[name]
    t = v[m].astype("f8")
    for step in (1, 4, 16, 64):
        rows = {}
        n, z = stored(np.rint(v.astype("f8") / step).astype("i4"), **gzip)
        rows["rounding"] = n, z * float(step)
        key, at = key_for("bench", name), np.arange(v.size).reshape(v.shape)
        n, z = stored(quantize(v, step, key, at).astype("i4"), **gzip)
        rows["dithered"] = n, restore(z, step, key, at)
        rows["SZ3"] = stored(v, **hdf5plugin.SZ3(absolute=step / 2))
        rows["ZFP"] = stored(v, **hdf5plugin.Zfp(accuracy=step / 2))
        bound = ct.mean(ct.redither(c, {name: step}), name)
        for k, (n, r) in rows.items():
            worst = np.abs(r.astype("f8") - v).max()
            r = r[m].astype("f8")
            b = max(bound.high - bound.estimate, bound.estimate - bound.low) if k == "dithered" else step / 2
            print(f"{name:8s} {step:4d}  {k:9s}{n:7d}  {100 * (r.mean() / t.mean() - 1):+11.4f}  {100 * (r.std() / t.std() - 1):+9.3f}  {100 * b / t.mean():9.4f}  {worst / step:.3f}")
