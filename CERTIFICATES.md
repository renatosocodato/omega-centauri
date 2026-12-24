# What the certificates guarantee, and why

A certificate bounds the difference between a statistic of the image before rounding and what the stored file can tell. It covers rounding only. It does not describe noise, segmentation, calibration or biological variation.

## Setting

A voxel value v is stored as z = round(v/s + u) and read as V = (z − u)s, with step s, h = s/2 and u uniform on (−½, ½), known to the reader. Then the error e = V − v is uniform on (−h, h) and independent of v, and errors of different voxels and channels are independent (Schuchman, 1964).

**Conditions**

1. The region was fixed without looking at the dithered values. Masks delivered with the cell satisfy this. A region drawn by thresholding the *stored* image does not; use `quantile` and `fraction_above`, or `delta=0`, there.
2. u behaves as random numbers independent of the image. It comes from SHA-256 of the cell's identity and content, expanded by a 32-bit hash, so this is a computational assumption, not a theorem.
3. "Before rounding" means the float32 values delivered to the package.

Certain bounds (`delta == 0`) need none of these.

## Certain bounds

Each v lies in [V − h, V + h]; a ratio a/d with d > 0 lies between the extremes of its corners. Means, order statistics and counts above a threshold never decrease when a voxel increases, so evaluating them at all lower and all upper ends bounds them. These bounds do not shrink with the number of voxels.

## Mean of a channel

A uniform variable on (−h, h) is sub-Gaussian with variance proxy h²/3. For n voxels, with probability at least 1 − δ:

|mean(V) − mean(v)| ≤ √(2 ln(2/δ) · h²/3 / n)

## Mean of a ratio

Let A = a + e and D = d + g, with half steps hₐ and h_d. Then

A/D − a/d = e/D + a(1/D − 1/d).

- **First term.** Given D, the sum of e/D is sub-Gaussian with proxy (hₐ²/3) Σ 1/D².
- **Second term, spread.** a/D varies within an interval of length 2|a|h_d/(d² − h_d²), so by Hoeffding's lemma its proxy is (|a|h_d/(d² − h_d²))².
- **Second term, bias.** E[1/D] = ln((d + h_d)/(d − h_d))/(2h_d), so 0 ≤ E[1/D] − 1/d ≤ h_d²/(3d(d² − h_d²)). This does not shrink with n and is added in full.

The unknown |a| and d are replaced by |A| + hₐ and D − h_d. That replacement is always valid, so it can only widen the interval. Each random term receives δ/2.

## Pearson correlation

Dither adds exactly h²/3 to each variance and nothing to the covariance, on average. The function subtracts it and bounds eight fluctuations at δ/8 each: two means, and two terms for each of the two variances and the covariance. For the variance these are 2x′e (proxy 4x′²h²/3) and e² (range h²); for the covariance, X′f (proxy X′²h²/3) and y′e. Deviations x′ from the true mean are replaced by their largest possible size.

## Groups of cells

If cell i has an interval that fails with probability δᵢ, all hold together except with probability Σδᵢ. Differences in means and Cliff's delta are monotone in every cell's value, so their ends come from the ends of the cells' intervals. The result bounds the statistic *that the unrounded images of the same cells would have given*. It is not a confidence interval for a population.

## Not covered

- **Thresholds, quantiles and rank correlation** gain nothing from dither: values just above and just below a threshold cannot be told apart. The first two have certain bounds; the third is not offered.
- **Texture features** have no certificate. See "Precision" in the README.

## Checks

`tests/test_certify.py` uses images chosen to be awkward (half steps, constants, checkerboards, dim and skewed values) and a large δ, where a mistake in the formulas would show as misses.
