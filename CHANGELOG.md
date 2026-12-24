# Changelog

## 0.2.0 (2026-12-24)

- Subtractive dither for rounded channels (format version 2; version 1 is still read).
- `certify`: intervals for what rounding did to means, ratios, correlations, quantiles, threshold fractions and group comparisons; `plan_steps`; `omegacen certify`.
- `[steps]` and `dither` settings.
- Temporary folders left by a killed run are removed by the next one.
- Fixed: a run with several workers could repeat forever when one input shared cells with several others, and inputs after one with mixed channels could be left out without a message.
- First public release, under the MIT licence.
- Corrected: the README of 0.1.0 gave 0.69% as the largest change in any feature. That held for one rounding grid only; see "Precision".

## 0.1.0 (2026-12-24)

First version: capsule and long-table sources, master and compact files, lineage, audit, catalog, and readers for Python, R and Julia.
