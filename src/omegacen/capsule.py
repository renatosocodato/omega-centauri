"""Read a capsule: one folder per cell with images (NPY or coordinate CSV), masks, features and settings."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .dither import key_for
from .model import SETTINGS, Cell

CROP_CSV = "matrices/processed_cell_crop_xyz_c.csv"
RATIO_CSV = "matrices/ratio_image_xyz.csv"
# Rounding steps in counts. See "Precision" in the README for how they were chosen.
STEPS = {"donor": 1.0, "acceptor": 1.0, "reporter": 2.0, "actin": 0.0625}
VERBATIM = {".csv", ".json", ".md", ".txt", ".toml", ".yaml", ".yml", ".xml"}
MASKS = {"cell": "images/mask_cell_zyx.npy", "texture": "images/mask_radiomics_eroded_zyx.npy"}
CLIP = 99.5
# Files whose content is rebuilt from the stored cell, so they are not kept as documents.
REBUILT = re.compile(r"(images/(raw|processed|mask|ratio|actin)_.*\.(npy|tiff?)|images/shell_masks_zyx\.npz|matrices/.*\.csv)$")


def is_capsule(folder):
    return (Path(folder) / SETTINGS).is_file()


def file_hashes(folder):
    out = {}
    for f in sorted(Path(folder).rglob("*")):
        if f.is_symlink():
            raise ValueError(f"links are not accepted: {f.relative_to(folder)}")
        if f.is_file() and f.name != ".DS_Store":
            with f.open("rb") as h:
                out[f.relative_to(folder).as_posix()] = hashlib.file_digest(h, "sha256").hexdigest()
    return out


def check_manifest(folder, hashes):
    manifest = Path(folder) / "manifest.json"
    if not manifest.is_file():
        return
    for name, meta in json.loads(manifest.read_text(encoding="utf-8"))["files"].items():
        if name not in hashes:
            # Large tables that repeat the arrays may be left out on purpose.
            if name.startswith("matrices/"):
                continue
            raise ValueError(f"missing file: {name}")
        if hashes[name] != meta["sha256"]:
            raise ValueError(f"file changed since the manifest was written: {name}")


def cell_id(meta):
    plate = re.search(r"(?:Rac1|RhoA|Cdc42)[A-Za-z0-9._-]*$", meta["plate_id"], re.I)
    name = (plate.group(0) if plate else meta["plate_id"]).lower()
    return f"{name}_{meta['well']}_f{int(meta['field'])}_c{int(meta['cell_id'])}"


def _grid(path, shape, channels=None):
    """Load a complete x,y,z[,c],value table into an array. Any gap, repeat or stray row is an error."""
    t = pd.read_csv(path, dtype={"value": "f8"})
    keys = (["c"] if channels else []) + ["z", "y", "x"]
    full = ((channels,) if channels else ()) + tuple(shape)
    index = [t[k].to_numpy() - (k == "c") for k in keys]
    if any(i.dtype.kind not in "iu" or i.min() < 0 or i.max() >= n for i, n in zip(index, full)):
        raise ValueError(f"{Path(path).name}: coordinates outside the crop")
    flat = np.ravel_multi_index(index, full)
    if len(flat) != np.prod(full) or np.bincount(flat, minlength=len(flat)).max() != 1:
        raise ValueError(f"{Path(path).name}: the table does not cover every voxel exactly once")
    out = np.empty(len(flat), "f4")
    out[flat] = t["value"].to_numpy()
    return out.reshape(full)


def _mask(path):
    a = np.load(path)
    if a.dtype.kind not in "biuf" or (a.dtype.kind == "f" and not np.isfinite(a).all()) or not (a > 0).any():
        raise ValueError(f"{path.name}: a mask must hold ordinary numbers and at least one voxel")
    return a > 0


def read_capsule(folder, exact=False, steps=None, dither=True):
    folder = Path(folder)
    hashes = file_hashes(folder)
    check_manifest(folder, hashes)
    settings = json.loads((folder / SETTINGS).read_text(encoding="utf-8"))
    meta = settings["cell"]
    n_channels, *shape = meta["crop_shape_czyx"]
    role = {k: v - 1 for k, v in meta["channel_roles_1based"].items()}
    if sorted(role.values()) != sorted(set(role.values()) & set(range(n_channels))):
        raise ValueError(f"channel roles must be different numbers from 1 to {n_channels}")
    if any(k.startswith("raw_") for k in role):
        raise ValueError("a channel role cannot start with raw_")

    npy = folder / "images/processed_cell_crop_czyx.npy"
    if npy.is_file():
        processed = np.load(npy)
    elif (folder / CROP_CSV).is_file():
        processed = _grid(folder / CROP_CSV, shape, n_channels)
    else:
        raise ValueError(f"no image: expected {npy.relative_to(folder)} or {CROP_CSV}")
    images = {k: processed[c] for k, c in role.items()}
    raw = folder / "images/raw_cell_crop_czyx.npy"
    if raw.is_file():
        raw = np.load(raw)
        images.update({"raw_" + k: raw[c] for k, c in role.items()})

    masks = {k: _mask(folder / f) for k, f in MASKS.items() if (folder / f).is_file()}
    if "texture" not in masks and (folder / RATIO_CSV).is_file():
        masks["texture"] = _grid(folder / RATIO_CSV, shape) != 0
    for name, a in {**images, **masks}.items():
        if a.shape != tuple(shape):
            raise ValueError(f"{name}: shape {a.shape} does not match the settings {tuple(shape)}")

    features = {}
    for f in [folder / "features/all_measurements.csv", *sorted((folder / "features/shells").glob("*_measurements.csv"))]:
        prefix = "" if f.name == "all_measurements.csv" else f.name.removesuffix("_measurements.csv") + "/"
        if f.is_file():
            with f.open(newline="", encoding="utf-8-sig") as h:
                for r in csv.DictReader(h):
                    if prefix + r["feature"] in features:
                        raise ValueError(f"{f.name}: repeated feature {r['feature']}")
                    features[prefix + r["feature"]] = float(r["value"])

    # Shell masks are recomputed on reading; refuse a capsule where that would not give the same voxels.
    shells = folder / "images/shell_masks_zyx.npz"
    if shells.is_file():
        with np.load(shells) as z:
            for key in z.files:
                if "cell" not in masks or not np.array_equal(z[key] > 0, shell(masks["cell"], meta["spacing_zyx_um"], float(key[1:-2]))):
                    raise ValueError(f"shell mask {key} does not follow its stated definition")

    documents, omitted = {}, []
    for name in hashes:
        if REBUILT.search(name):
            continue
        if Path(name).suffix.lower() in VERBATIM:
            documents[name] = (folder / name).read_bytes()
        else:
            omitted.append(name)
    steps = {} if exact else {k: v for k, v in {**STEPS, **(steps or {})}.items() if k in images}
    source = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    x0, y0 = meta["crop_bounds_xyxy"][:2]
    return Cell(id=cell_id(meta), images=images, support=np.ones(shape, bool), masks=masks,
                steps=steps, keys={k: key_for(cell_id(meta), source, k) for k in steps} if dither else {},
                spacing_zyx_um=tuple(meta["spacing_zyx_um"]), origin_zyx=(0, y0, x0), features=features, documents=documents,
                source_sha256=source, omitted=omitted)


def shell(mask, spacing_zyx_um, width_um):
    """Boundary band of the cell, by the capsule's definition."""
    from scipy.ndimage import distance_transform_edt
    return mask & (distance_transform_edt(mask, sampling=spacing_zyx_um) <= width_um)


def derive(cell):
    """Ratio and calibrated actin images, by the capsule's own definitions."""
    settings = json.loads(cell.documents[SETTINGS])
    cal = settings["provisional_calibration"]["record"]
    if cal["method"] != "multiplicative":
        raise ValueError(f"calibration method {cal['method']} is not supported")
    lo, hi = settings["quantifier_settings"]["valid_range"]
    texture = cell.masks["texture"]
    mask = cell.masks.get("cell", texture)
    ratio = np.zeros(cell.shape, "f4")
    ratio[mask] = cell.images["acceptor"][mask] / (cell.images["donor"][mask] + 1e-10)
    good = mask & (ratio >= lo) & (ratio <= hi)
    ratio[mask & ~good] = np.median(ratio[good])
    ratio[~texture] = 0
    actin, out = cell.images["actin"][texture], {"ratio": ratio}
    for name, v in (("actin_linear", actin / cal["linear_scale"]), ("actin_asinh", np.arcsinh(actin / cal["scale"] / cal["cofactor"]))):
        out[name] = np.full(cell.shape, np.median(v), "f4")
        out[name][texture] = np.minimum(v, np.percentile(v, CLIP))
    return out
