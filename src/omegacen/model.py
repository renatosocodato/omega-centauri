"""The in-memory cell that every source produces and every file stores."""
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
