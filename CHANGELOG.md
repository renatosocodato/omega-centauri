# Changelog

## 0.4.0 (2026-12-24)

- New command `omegacen upgrade`: master files of format version 1, or written before 0.3.0, are written again from their sources, so they gain dither and checksums on structure. The old file is kept in `retired/`, and `audit` follows the replacement.

## 0.3.0 (2026-12-24)

Hardened after deliberate attempts to break it. Each case is now a test in `tests/test_adversarial.py`.

- A changed bit in a file's structure could give wrong values without an error. New files carry checksums on structure as well as on values.
- The master could be overwritten when the compact folder was the same folder. The two must now be separate.
- A channel role of 0, or two roles for one channel, silently picked the wrong channel. Now refused.
- Cell ids with slashes could write outside the output folder, and links inside a capsule folder could bring in other files. Both are refused.
- A master of more than about 250 files could not be opened. At most 32 files are now open at once.
- A lineage file cut short by a crash blocked every later run. It is now repaired.
- An unforeseen error in one input stopped all others. Only that input is now rejected.
- `audit` reads every value of the compact copies. `run` rebuilds copies that are missing or cannot be opened; delete one with damaged values and it is rebuilt too.
- Settings, lineage and tables are UTF-8 on every system. A complete line in the lineage file is never removed.
- A rounded `raw_` channel in a plain table, or a value rounded over a power of two, no longer stops the compact copy.
- A run stops early when the disk is nearly full.
- `extract --csv` gives a plain table its original coordinates back, and `certify` works on plain tables.
- With one worker, scripts and notebooks no longer need a main guard.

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
