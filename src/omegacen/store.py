"""Write, read and verify Omega Centauri files. The layout is described in FORMAT.md."""
import functools
import hashlib
import os
import tempfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from .dither import quantize, restore
from .model import Cell, check_cell

FORMAT, FORMAT_VERSION = "omegacen", 2  # version 1 had no dither; both are read
CHUNK = 65536
# shuffle and gzip are part of every HDF5 build, so R and Julia need no plugin.
FILTERS = dict(compression="gzip", compression_opts=6, shuffle=True, fletcher32=True)


class _Column:
    """A growing 1D dataset plus the start position of each cell (-1 where the cell has no such item)."""

    def __init__(self, group, name, dtype):
        self.group = group.create_group(name)
        self.data = self.group.create_dataset("values", (0,), dtype, maxshape=(None,), chunks=(CHUNK,), **FILTERS)
        self.start, self.keys = {}, {}

    def append(self, cell, values):
        n = len(self.data)
        self.data.resize(n + len(values), 0)
        self.data[n:] = values
        self.start[cell] = n


def _encode(cell, name):
    image, step = cell.images[name], cell.steps.get(name)
    v = image[cell.support]
    if not step:
        return v
    key = cell.keys.get(name)
    v = quantize(v, step, key, None if key is None else np.flatnonzero(cell.support))
    # Judged on the stored integers, which are the same when a cell is read and written again.
    top = (np.abs(v).max() + 0.5) * step
    if not (top <= np.finfo("f4").max and np.spacing(np.float32(top)) <= step / 4):
        raise ValueError(f"{cell.id!r}: step {step:g} of {name} is finer than float32 can hold; store it exactly")
    return v.astype("i4")


def write_part(path, cells, profile="master"):
    """Write cells to a new file. It appears only when complete, and an existing file is never replaced."""
    from . import __version__
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    os.close(fd)
    rows, columns, blobs, links, feature_index, table, seen = [], {}, {}, [], {}, None, set()
    try:
        # The v110 layout puts a checksum on every attribute and index; FILTERS put one on every block of values.
        with h5py.File(tmp, "w", libver=("v110", "v110")) as h:
            about = dict(format=FORMAT, profile=profile, software="omegacen " + __version__,
                         created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            # Fixed-length text sits in the checksummed header; ordinary Python text would not.
            h.attrs.update({k: np.bytes_(v) for k, v in about.items()}, format_version=FORMAT_VERSION)
            groups = {k: h.create_group(k) for k in ("images", "masks", "documents")}
            store = groups["documents"].create_dataset("bytes", (0,), "u1", maxshape=(None,), chunks=(CHUNK,), **FILTERS)

            for i, cell in enumerate(cells):
                check_cell(cell)
                if cell.id in seen:
                    raise ValueError(f"repeated cell {cell.id}")
                seen.add(cell.id)
                for name in cell.images:
                    v, step = _encode(cell, name), float(cell.steps.get(name, 0))
                    key = cell.keys.get(name) if step else None
                    c = columns.get(("images", name))
                    if c is None:
                        c = columns["images", name] = _Column(groups["images"], name, v.dtype)
                        c.data.attrs["step"], c.data.attrs["dither"] = step, int(key is not None)
                    if c.data.dtype != v.dtype or c.data.attrs["step"] != step or c.data.attrs["dither"] != (key is not None):
                        raise ValueError(f"{cell.id}: {name} is stored differently from earlier cells")
                    c.append(i, v)
                    if key is not None:
                        c.keys[i] = key
                for name, mask in {"support": cell.support, **cell.masks}.items():
                    if ("masks", name) not in columns:
                        columns["masks", name] = _Column(groups["masks"], name, "u1")
                    columns["masks", name].append(i, np.packbits(mask))
                for name, data in cell.documents.items():
                    digest = hashlib.sha256(data).hexdigest()
                    if digest not in blobs:  # a document shared by many cells is stored once
                        blobs[digest] = (len(blobs), len(store), len(data))
                        n = len(store)
                        store.resize(n + len(data), 0)
                        store[n:] = np.frombuffer(data, "u1")
                    links.append((i, blobs[digest][0], name))
                if cell.features:
                    new = [f for f in cell.features if f not in feature_index]
                    feature_index.update({f: len(feature_index) + k for k, f in enumerate(new)})
                    width = len(feature_index)
                    if table is None:
                        table = h.create_dataset("features/values", (0, width), "f4", maxshape=(None, None), fillvalue=np.nan,
                                                 chunks=(max(1, min(256, 262144 // width)), width), **FILTERS)
                    table.resize((i + 1, width))
                    line = np.full(width, np.nan, "f4")
                    line[[feature_index[f] for f in cell.features]] = list(cell.features.values())
                    table[i] = line
                rows.append(dict(id=cell.id, shape_zyx=cell.shape, spacing_zyx_um=cell.spacing_zyx_um, origin_zyx=cell.origin_zyx,
                                 voxel_count=int(cell.support.sum()), source_sha256=cell.source_sha256))
            if not rows:
                raise ValueError("no cells")

            def save(name, values):
                values = np.array(values)
                if values.dtype.kind == "U":
                    values = np.char.encode(values, "utf-8")
                h.create_dataset(name, data=values, **FILTERS)

            for k in rows[0]:
                save("cells/" + k, [r[k] for r in rows])
            for c in columns.values():
                c.group.create_dataset("start", data=np.array([c.start.get(i, -1) for i in range(len(rows))], "i8"), **FILTERS)
                if c.keys:  # float64 holds 32-bit numbers exactly, and R has no unsigned integers
                    c.group.create_dataset("key", data=np.array([c.keys.get(i, (0, 0)) for i in range(len(rows))], "f8"), **FILTERS)
            if table is not None:
                table.resize((len(rows), len(feature_index)))
                save("features/names", list(feature_index))
            if links:
                save("documents/sha256", list(blobs))
                save("documents/start", [b[1] for b in blobs.values()])
                save("documents/count", [b[2] for b in blobs.values()])
                save("documents/link_cell", [k[0] for k in links])
                save("documents/link_document", [k[1] for k in links])
                save("documents/link_name", [k[2] for k in links])
        os.chmod(tmp, 0o644)
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    return path


def _guarded(f):
    """Whatever a damaged file makes HDF5 or NumPy raise, say that the file is damaged."""
    @functools.wraps(f)
    def run(self, *args, **options):
        if self._closed:
            raise ValueError(f"{self.path} is closed")
        try:
            return f(self, *args, **options)
        except MemoryError:
            raise
        except Exception as e:
            raise ValueError(f"{self.path}: damaged ({type(e).__name__}: {e})") from e
    return run


class Part:
    """One Omega Centauri file. At most MAX_OPEN files stay open; others reopen when needed."""

    MAX_OPEN = 32
    _open = OrderedDict()

    def __init__(self, path):
        self.path, self._h, self._closed = Path(path), None, False
        try:
            self._load()
        except Exception as e:  # a damaged file can fail in many ways
            self.close()
            if isinstance(e, FileNotFoundError):
                raise
            raise ValueError(f"{path}: damaged, or not an Omega Centauri file ({e})") from None

    @property
    def h(self):
        if self._closed:
            raise ValueError(f"{self.path} is closed")
        if self._h is None:
            self._h = h5py.File(self.path, "r")
        Part._open[id(self)] = self
        Part._open.move_to_end(id(self))
        while len(Part._open) > self.MAX_OPEN:
            Part._open.popitem(last=False)[1]._release()
        return self._h

    def _release(self):
        if self._h is not None:
            self._h.close()
            self._h = None

    def _load(self):
        text = {k: v.decode() if isinstance(v, bytes) else str(v) for k, v in self.h.attrs.items()}  # version 1 had plain text
        self.profile = text.get("profile")
        if text.get("format") != FORMAT or self.profile not in ("master", "compact") or self.h.attrs.get("format_version") not in (1, FORMAT_VERSION):
            raise ValueError(f"{self.path}: not an Omega Centauri file of version {FORMAT_VERSION} or earlier")
        self.cells = {k: v[...] for k, v in self.h["cells"].items()}
        self.ids = [i.decode() for i in self.cells["id"]]
        self._row = {c: i for i, c in enumerate(self.ids)}
        self._start = {(g, n): self.h[g][n]["start"][...] for g in ("images", "masks") for n in self.h[g]}
        self._docs = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        Part._open.pop(id(self), None)
        self._release()
        self._closed = True

    @property
    def image_names(self):
        return list(self.h["images"])

    @property
    def feature_names(self):
        return [n.decode() for n in self.h["features/names"][...]] if "features" in self.h else []

    @_guarded
    def check(self):
        """Read every stored value once, so that HDF5 compares each block with its checksum."""
        def visit(_, d):
            if isinstance(d, h5py.Dataset):
                for a in range(0, len(d), n := max(1, d.chunks[0] if d.chunks else len(d))):
                    d[a:a + n]
        self.h.visititems(visit)

    @_guarded
    def features(self):
        """All cells at once: array of shape (cells, features)."""
        return self.h["features/values"][...] if "features" in self.h else np.empty((len(self.ids), 0), "f4")

    def _mask(self, name, i, shape):
        n, a = int(np.prod(shape)), self._start["masks", name][i]
        return np.unpackbits(self.h["masks"][name]["values"][a:a + (n + 7) // 8], count=n).astype(bool).reshape(shape)

    def documents(self, cell_id):
        return self._documents(self._row[cell_id])

    @_guarded
    def _documents(self, i):
        if "link_cell" not in self.h["documents"]:
            return {}
        if self._docs is None:
            self._docs = {k: v[...] for k, v in self.h["documents"].items() if k != "bytes"}
        d, out = self._docs, {}
        for k in np.flatnonzero(d["link_cell"] == i):
            a, n = (int(d[c][d["link_document"][k]]) for c in ("start", "count"))
            out[d["link_name"][k].decode()] = self.h["documents/bytes"][a:a + n].tobytes()
        return out

    def read(self, cell_id, images=None, documents=True):
        """Return a Cell. Pass `images` to load only some of them."""
        i = self._row[cell_id]
        for name in images or ():
            if ("images", name) not in self._start:
                raise KeyError(f"no channel {name!r}; there are {', '.join(self.image_names)}")
        return self._read(cell_id, i, images, documents)

    @_guarded
    def _read(self, cell_id, i, images, documents):
        shape = tuple(int(n) for n in self.cells["shape_zyx"][i])
        masks = {n: self._mask(n, i, shape) for g, n in self._start if g == "masks" and self._start[g, n][i] >= 0}
        support, out, steps, keys = masks.pop("support"), {}, {}, {}
        position = np.flatnonzero(support)
        for name in images or self.image_names:
            a = self._start["images", name][i]
            if a < 0:
                continue
            data = self.h["images"][name]["values"]
            v, step = data[a:a + int(self.cells["voxel_count"][i])], float(data.attrs["step"])
            if step:
                if data.attrs.get("dither", 0):
                    keys[name] = tuple(int(k) for k in self.h["images"][name]["key"][i])
                v, steps[name] = restore(v, step, keys.get(name), position).astype("f4"), step
            if support.all():
                out[name] = v.reshape(shape)
            else:  # missing voxels need NaN, so integers are returned as floats
                out[name] = np.full(shape, np.nan, v.dtype if v.dtype.kind == "f" else "f8")
                out[name][support] = v
        features = dict(zip(self.feature_names, self.h["features/values"][i].tolist())) if "features" in self.h else {}
        return Cell(id=cell_id, images=out, support=support, masks=masks, steps=steps, keys=keys,
                    spacing_zyx_um=tuple(self.cells["spacing_zyx_um"][i].tolist()), origin_zyx=tuple(self.cells["origin_zyx"][i].tolist()),
                    features={k: v for k, v in features.items() if v == v}, documents=self.documents(cell_id) if documents else {},
                    source_sha256=self.cells["source_sha256"][i].decode())


class Master:
    """A folder of Omega Centauri files read as one dataset."""

    def __init__(self, folder):
        if not Path(folder).is_dir():
            raise FileNotFoundError(f"no such folder: {folder}")
        self.parts = [Part(p) for p in sorted(Path(folder).glob("*.h5"))]
        self._where = {}
        for part in self.parts:
            for c in part.ids:
                if c in self._where:
                    raise ValueError(f"{c} is in both {self._where[c].path.name} and {part.path.name}")
                self._where[c] = part

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for p in self.parts:
            p.close()

    def __len__(self):
        return len(self._where)

    def __iter__(self):
        return iter(self._where)

    def __contains__(self, cell_id):
        return cell_id in self._where

    def __getitem__(self, cell_id):
        return self.read(cell_id)

    @property
    def ids(self):
        return list(self._where)

    def part_of(self, cell_id):
        return self._where[cell_id]

    def read(self, cell_id, **options):
        return self._where[cell_id].read(cell_id, **options)

    def features(self):
        """(ids, names, matrix) over every file. A feature absent from a file is NaN."""
        names = list(dict.fromkeys(n for p in self.parts for n in p.feature_names))
        column, blocks = {n: i for i, n in enumerate(names)}, []
        for p in self.parts:
            block = np.full((len(p.ids), len(names)), np.nan, "f4")
            block[:, [column[n] for n in p.feature_names]] = p.features()
            blocks.append(block)
        return self.ids, names, np.concatenate(blocks) if blocks else np.empty((0, 0), "f4")


def verify_cell(source, stored):
    """Compare a stored cell with its source. Returns a list of problems; empty means verified."""
    bad = [k for k in ("shape", "origin_zyx", "source_sha256", "documents") if getattr(source, k) != getattr(stored, k)]
    if not np.array_equal(source.spacing_zyx_um, stored.spacing_zyx_um, equal_nan=True):
        bad.append("spacing_zyx_um")
    if "shape" in bad:
        return bad
    if not np.array_equal(source.support, stored.support):
        return bad + ["support"]
    if set(source.masks) != set(stored.masks) or any(not np.array_equal(m, stored.masks[k]) for k, m in source.masks.items()):
        bad.append("masks")
    if set(source.images) != set(stored.images):
        return bad + ["image names"]
    for k, image in source.images.items():
        a, b = image[source.support], stored.images[k][source.support]
        if step := source.steps.get(k):
            # float32 spacing: the stored value is exact, its float32 copy may differ in the last digit
            ok = (np.abs(a.astype("f8") - b) <= step / 2 + np.spacing(np.abs(a).astype("f4"))).all()
        else:
            ok = np.array_equal(a, b)
        if not ok:
            bad.append("image " + k)
    f = {k: v for k, v in source.features.items() if v == v}
    if set(f) != set(stored.features) or not np.allclose([stored.features[k] for k in f], list(f.values()), rtol=1e-6, atol=1e-37):
        bad.append("features")
    return bad
