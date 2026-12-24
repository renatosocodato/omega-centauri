"""The in-memory cell that every source produces and every file stores."""
import re
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage as ndi

SETTINGS = "features/settings_and_provenance.json"


@dataclass
class Cell:
    id: str
    images: dict                     # name -> 3D array, Z Y X
    support: np.ndarray              # voxels that hold a value; all others are missing, not zero
    masks: dict = field(default_factory=dict)       # name -> 3D bool array
    steps: dict = field(default_factory=dict)       # name -> rounding step; absent = stored exactly
    keys: dict = field(default_factory=dict)        # name -> dither key; absent = plain rounding
    spacing_zyx_um: tuple = (np.nan,) * 3
    origin_zyx: tuple = (0, 0, 0)    # position of voxel (0, 0, 0) in the source image, in voxels
    features: dict = field(default_factory=dict)
    documents: dict = field(default_factory=dict)   # path -> bytes, kept verbatim
    source_sha256: str = ""
    omitted: list = field(default_factory=list)     # source files neither stored nor rebuilt

    @property
    def shape(self):
        return self.support.shape


def check_cell(cell):
    """Refuse a cell that could not be stored, read or extracted faithfully."""
    def need(ok, why):
        if not ok:
            raise ValueError(f"{cell.id!r}: {why}")

    need(isinstance(cell.id, str) and 0 < len(cell.id) <= 200 and cell.id.isprintable() and cell.id == cell.id.strip()
         and not re.search(r"[/\\]", cell.id) and cell.id not in (".", ".."), "a cell id must be printable text without slashes")
    for name in [*cell.images, *cell.masks]:
        need(re.fullmatch(r"\w[\w .+-]*", name), f"unsuitable channel or mask name {name!r}")
    need("support" not in cell.masks, "'support' is a reserved mask name")
    need(cell.images, "no images")
    shape = np.shape(cell.support)
    need(len(shape) == 3 and np.asarray(cell.support).dtype == bool and cell.support.any(), "support must be a non-empty 3D mask")
    for name, m in cell.masks.items():
        need(np.shape(m) == shape and np.asarray(m).dtype == bool, f"mask {name} does not match the image")
    for k in ("spacing_zyx_um", "origin_zyx"):
        need(np.shape(getattr(cell, k)) == (3,), f"{k} needs three numbers")
    spacing = np.asarray(cell.spacing_zyx_um, float)
    need(np.isnan(spacing).all() or (np.isfinite(spacing) & (spacing > 0)).all(), "voxel spacing must be positive")
    for name, image in cell.images.items():
        need(np.shape(image) == shape, f"image {name} does not match the support")
        v = image[cell.support]
        need(v.dtype.kind in "fiu", f"image {name} has unsupported type {v.dtype}")
        need(v.dtype.kind != "f" or np.isfinite(v).all(), f"non-finite value in {name}")
        if name in cell.steps:
            step, top = cell.steps[name], float(np.abs(v.astype("f8")).max())
            need(np.isfinite(step) and step > 0, f"the step of {name} must be positive")
            need(top / step < 2**31 - 2, f"{name} is too large for step {step:g}")
            need(np.spacing(np.float32(top)) <= step / 4, f"step {step:g} of {name} is finer than float32 can hold; store it exactly")
    need(set(cell.keys) <= set(cell.steps) <= set(cell.images), "steps or dither keys without an image")
    values = np.array(list(cell.features.values()), "f8")
    need((np.abs(values[np.isfinite(values)]) <= np.finfo("f4").max).all(), "a feature is too large for float32")


def compact(cell, margin=3):
    """The light version for modelling: processed images near the cell, masks, features and settings."""
    mask = cell.masks.get("cell", cell.masks.get("texture"))
    support = cell.support
    if mask is not None:
        outline = ndi.binary_fill_holes(mask.any(0))
        if margin:
            outline = ndi.binary_dilation(outline, iterations=margin)
        support = support & outline
    return replace(cell, support=support, images={k: v for k, v in cell.images.items() if not k.startswith("raw_")},
                   documents={k: v for k, v in cell.documents.items() if k == SETTINGS})
