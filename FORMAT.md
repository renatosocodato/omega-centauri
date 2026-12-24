# File format, version 2

Plain HDF5 with built-in filters only (shuffle, gzip, Fletcher-32). Root attributes: `format` = `omegacen`, `format_version`, `profile` (`master` or `compact`), `software`, `created_utc`.

| Path | Content |
|---|---|
| `cells/id`, `shape_zyx`, `spacing_zyx_um`, `origin_zyx`, `voxel_count`, `source_sha256` | one row per cell; origin in voxels of the source image |
| `images/<name>/values` | values of all cells end to end, supported voxels only; see "Reading a value" |
| `images/<name>/start` | first value of each cell; -1 if the cell lacks this image |
| `images/<name>/key` | two 32-bit numbers per cell, present if attribute `dither` = 1 |
| `masks/<name>/values`, `start` | bitmaps, most significant bit first; each cell starts on a new byte |
| `masks/support` | voxels that hold a value; all others are missing |
| `features/values`, `names` | cells × features, float32, NaN if absent |
| `documents/bytes`, `sha256`, `start`, `count` | distinct documents, end to end |
| `documents/link_cell`, `link_document`, `link_name` | which cell has which document, and its original path |

Voxel order is Z, Y, X with X fastest. Raw channels carry the prefix `raw_`. Row numbers and positions start at 0.

## Reading a value

With z the stored number, `step` and `dither` attributes of `values`:

- `step` = 0: the value is z.
- `step` > 0, `dither` = 0: the value is z × step.
- `step` > 0, `dither` = 1: the value is (z − u) × step.

u depends on the cell's key (k1, k2) and the voxel's position p in the full crop (0-based, X fastest), whether or not all voxels are stored:

```text
mix(x):  x ^= x >> 17;  x *= 0xED5AD4BB;  x ^= x >> 11;  x *= 0xAC4C1B51
         x ^= x >> 15;  x *= 0x31848BAB;  x ^= x >> 14          (unsigned 32-bit)
u = (mix(mix(p ^ k1) ^ k2) + 0.5) / 2^32 - 0.5
```

Check: k1 = 1, k2 = 2 gives u = -0.2028149, 0.4448228, -0.1953169 for p = 0, 1, 2.

Version 1 files have no `dither` attribute and are still read.
