# Omega Centauri

Collapse per-voxel CSV tables of segmented 3D cells into small, verified HDF5 master files.

Omega Centauri is the largest globular cluster of the Milky Way, about ten million stars packed into one object, and probably the core of a lost dwarf galaxy. This package does the same with cells.

A long table writes the coordinates of every voxel as text. Here position follows from the shape and the voxel order, so only intensities are stored. Many cells share one file.

## Plug and play

```bash
pip install omega-centauri
omegacen init                   # writes omegacen.toml
cp delivery.zip incoming/       # zips, capsule folders or, with [table], plain CSVs
omegacen run
```

`run` handles only what is new. For each input it checks the manifest, writes the cells, reads them back, compares every value with the source, and only then publishes the file and records the lineage. A bad input is rejected with its reason and the others continue. Inputs are never changed or deleted.

| Output | Content |
|---|---|
| `packs/master/` | everything: the archive and starting point for all modelling |
| `packs/compact/` | light copies for modelling: processed channels near the cell, masks, features, settings |
| `registry/lineage.jsonl` | one line per cell or rejected input: source and file hashes, software version, what was not stored |
| `registry/master_catalog.csv` | one row per cell, joined with your annotation table |

`omegacen audit` compares every master file with the hash in the lineage.

`omegacen upgrade` writes master files of an earlier format again, from their sources. A file is replaced only if all its cells are found in an unchanged source; the old file is moved to `retired/` inside the master folder, and the lineage records which file replaced which.

## Size

Measured on one real cell of 7 × 196 × 284 voxels and 4 channels; per-cell values come from a file of 24 simulated copies with added noise. The last column extrapolates from that cell.

| | Per cell | One million cells |
|---|---|---|
| Capsule as delivered | 83.9 MB | 84 TB |
| Its three coordinate CSVs | 40.6 MB | 41 TB |
| **Master** | **2.7 MB** | **2.7 TB** |
| **Compact** | **0.48 MB** | **0.5 TB** |

A file with one cell is larger (3.0 and 0.6 MB), because names and structure are stored once per file.

## What the master guarantees

| Content | In the master |
|---|---|
| Raw counts, all masks | identical |
| CSV, JSON, text and settings files | identical, byte for byte; shared ones stored once |
| Processed channels, whole crop | within half a rounding step; identical with `exact = true` |
| Ratio, calibrated actin, shell masks | computed on reading by the capsule's definitions |
| Feature table | float32 for fast access; full digits remain in the stored files |
| Preview pictures and other files | not stored; named in the lineage under `not_stored` |

If a delivery has only CSV tables, the processed channels come from the CSV, and raw counts are absent because the CSV does not contain them.

## Precision

Default steps, in counts: donor and acceptor 1, reporter 2, actin 1/16. Change them under `[steps]` in `omegacen.toml`.

**Rounding is dithered.** A known pseudo-random offset is added before rounding and removed on reading. File size is about the same at these steps, and the errors no longer depend on the image. This matters most for dim channels: on one real cell, rounding a reporter channel of median 20 counts to steps of 64 changed its mean by −33%; with dither, by +0.06%.

**Texture features.** 851 PyRadiomics features were recomputed from one real cell under four dither draws and four plain rounding grids. In six of the eight runs no feature changed by more than 1.6%; the median change, measured in six runs, was below 0.05%. The exception is instructive. In the other two runs, one dithered and one plain, up to 30 features of the asinh actin image changed by 1 to 24%. The darkest voxel of that image lies 0.009 bin widths from a bin edge, and crossing it renumbers every grey level. Any small change to the image can do this, so treat such features with care whatever the storage. The delivered feature tables are kept unchanged in the master.

## Certificates

A reader who has only the stored file can bound what rounding did to a statistic:

```bash
omegacen certify packs/master acceptor/donor > ratio.csv
```

```python
from omegacen import certify
i = certify.mean(cell, "acceptor/donor")      # estimate, low, high, delta
certify.correlation(cell, "donor", "actin")
certify.quantile(cell, "acceptor/donor", 0.9)
certify.compare(intervals_a, intervals_b)     # difference in means and Cliff's delta between two groups of cells
certify.plan_steps(pilot_cells, {"acceptor/donor": 0.001})   # coarsest steps that keep this mean within 0.1%
```

On the real cell, the mean ratio is known to ±0.004% with failure probability at most one in a million. Without dither the certain bound is ±0.2%. Nothing is assumed about the image, but the region must be fixed before looking at the stored values. The certificates cover rounding, not biology. Conditions and proofs: [CERTIFICATES.md](https://github.com/renatosocodato/omega-centauri/blob/main/CERTIFICATES.md).

`plan_steps` protects only the means you name, not texture.

## Compared with other codecs

`benchmarks/compare_codecs.py` runs the same error bound through SZ3 and ZFP. On the real cell, SZ3 files were about the same size at a step of 1, 10 to 18% smaller at 4, and 1.5 to 7 times smaller at 16 to 64. Use SZ3 if size alone matters. What this package adds is a guarantee on region means that is 80 to 90 times tighter than the error bound itself, using filters built into every HDF5 library.

## Reading

```python
import omegacen
with omegacen.open_master("packs/compact") as m:
    ids, names, table = m.features()          # every cell at once
    cell = m[ids[0]]                          # images, masks, features, documents
    actin = m.read(ids[0], images=["actin"])  # one channel only
    images = omegacen.derive(cell)            # ratio, actin_linear, actin_asinh
```

R (`rhdf5`) and Julia (`HDF5.jl`) readers are included; `omegacen readers` prints their folder. Both provide `read_cell(path, id)`. Voxels that were not stored read as missing, never as zero.

```bash
omegacen info packs/master
omegacen extract packs/master CELL_ID out/          # original documents plus arrays
omegacen extract packs/master CELL_ID out/ --csv    # one long table
```

## Plain tables

With a `[table]` section in `omegacen.toml`, any CSV with one row per voxel is accepted, with one cell per file or many cells told apart by `key` columns. Values are kept exactly in the `dtype` you declare; values that do not fit are refused, as are repeated voxels and columns that would be lost. Coordinates must be voxel indices. Each CSV is read into memory whole. Certificates then cover all stored voxels, since a plain table has no masks.

## Limits

- Version 0.4; the format may change before 1.0. See [FORMAT.md](https://github.com/renatosocodato/omega-centauri/blob/main/FORMAT.md).
- Capsule calibration must use the `multiplicative` method.
- Tested on Linux, macOS and Windows. On Windows nothing prevents two runs at once in the same folder.
- The background in compact files is limited to a 3-pixel margin.

## Related work

The ingredients are known and the combination is, to our knowledge, new. [NOVELTY.md](https://github.com/renatosocodato/omega-centauri/blob/main/NOVELTY.md) lists the closest earlier work and the limits of the search.

## Licence

MIT. See [LICENSE](https://github.com/renatosocodato/omega-centauri/blob/main/LICENSE).
