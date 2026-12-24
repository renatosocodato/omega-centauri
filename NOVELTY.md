# Relation to earlier work

Searched on 24 December 2026: about 50 web and literature queries, in English, by an AI assistant. No patent search and no systematic search of theses or citing papers. Several papers were read only as abstracts. "Not found" is therefore weak evidence.

## Already known; not claimed here

| Idea | Earlier work |
|---|---|
| Subtractive dither makes errors independent of the data | Schuchman 1964 |
| Subtractive dither for storing scientific images | [Pence, White & Seaman 2010](https://arxiv.org/abs/1007.1179) (FITS), [Dysco](https://arxiv.org/abs/1609.02019) |
| Bounding derived quantities, including ratios, from compressed data and error bounds alone | [Wu et al. 2024](https://arxiv.org/abs/2411.05333) |
| Uncertainty of quantities composed after compression, over regions and across fields | [TOPIQ 2026](https://arxiv.org/abs/2608.26912) (statistical, from error metadata) |
| Choosing error bounds from a tolerance on a derived quantity | [Jiao et al. 2022](https://www.vldb.org/pvldb/vol16/p697-liang.pdf), [QPET 2025](https://arxiv.org/abs/2412.02799) |
| Safeguards for pointwise and neighbourhood quantities | [Compression Safeguards 2026](https://gmd.copernicus.org/articles/19/11265/2026/) |
| Probabilistic √n bounds for randomised rounding | [Stochastic rounding](https://arxiv.org/abs/2207.10321) |
| Rank tests on quantised or interval data | [Perolat et al. 2015](https://www.lirmm.fr/~strauss/Publications/StraussPerolatCousoLoquin2015.pdf) |
| Single-cell image collections in HDF5 | [scPortrait](https://pypi.org/project/scportrait/) |
| Compression within microscope noise | [B³D](https://github.com/ome/B3D) |
| Texture features surviving quantisation aligned with their bins | [Avcıbaş 2026](https://consensus.app/papers/details/w:5d224615-dab0-4cb5-a21b-c1d4b749b946/) |

## What we did not find elsewhere

> To our knowledge, this is the first storage format for segmented cell images that uses subtractive dither so that a reader without the original data can compute finite-sample intervals for the rounding error of prespecified masked means, channel ratios and channel correlations, and carry them together across cells to a two-group comparison.

The ingredients are known; the combination and its application are the contribution. TOPIQ is the closest work and names choosing error bounds as future work.
