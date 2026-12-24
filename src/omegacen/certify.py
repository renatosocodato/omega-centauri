"""How far can a statistic of the original image be from the one computed on the stored image?

Every function needs only the stored cell. The answer is an interval that contains the statistic of the image
before rounding. With `delta == 0` that is certain. Otherwise it fails with probability at most `delta`; the only
randomness is the dither, and nothing is assumed about the image. The intervals say nothing about biological or
measurement variation. Proofs are in CERTIFICATES.md.
"""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .dither import key_for, quantize, restore


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    delta: float = 0.0

    @property
    def halfwidth(self):
        return (self.high - self.low) / 2


def _check_delta(delta, zero=True):
    if not (0 <= delta < 1) or (delta == 0 and not zero):
        raise ValueError("delta must be " + ("at least 0" if zero else "above 0") + " and below 1")


def _channel(cell, name, region):
    """Stored values in float64, half the rounding step, and whether the error is dithered (or absent)."""
    if region is None or (region == "cell" and not cell.masks):  # a plain table has no masks: use every stored voxel
        mask = cell.support
    elif region in cell.masks:
        mask = cell.masks[region]
    else:
        raise ValueError(f"{cell.id}: no region {region!r}; there are {', '.join(cell.masks) or 'none'}")
    if not mask.any():
        raise ValueError(f"{cell.id}: the region is empty")
    if (mask & ~cell.support).any():
        raise ValueError(f"{cell.id}: part of the region is not stored")
    if name not in cell.images:
        raise ValueError(f"{cell.id}: no channel {name!r}; there are {', '.join(cell.images)}")
    v, step, key = cell.images[name][mask].astype("f8"), cell.steps.get(name), cell.keys.get(name)
    if not np.isfinite(v).all():
        raise ValueError(f"{cell.id}: non-finite value in {name}")
    if not step:
        return v, 0.0, True
    at = np.flatnonzero(mask)
    return restore(quantize(v, step, key, at), step, key, at), step / 2, key is not None  # removes the float32 rounding


def _terms(cell, expression, region):
    names = [n.strip() for n in expression.split("/")]
    if len(names) > 2:
        raise ValueError("use one channel, or a ratio of two: 'acceptor/donor'")
    if len(set(names)) != len(names):
        raise ValueError("the two channels of a ratio must differ")
    return [_channel(cell, n, region) for n in names]


def _range(terms, cell):
    """Lowest and highest possible original value of every voxel."""
    (a, ha, _), *rest = terms
    lo, hi = a - ha, a + ha
    if not rest:
        return lo, hi
    d, hd, _ = rest[0]
    if (d - hd).min() <= 0:
        raise ValueError(f"{cell.id}: the denominator can reach zero in some voxels; use a smaller step or a brighter region")
    return np.minimum(lo / (d - hd), lo / (d + hd)), np.maximum(hi / (d - hd), hi / (d + hd))


def _stored(terms):
    return terms[0][0] if len(terms) == 1 else terms[0][0] / terms[1][0]


def mean(cell, expression, region="cell", delta=1e-6):
    """Mean of a channel, or of the voxelwise ratio of two channels, over a region."""
    _check_delta(delta)
    terms = _terms(cell, expression, region)
    lo, hi = _range(terms, cell)
    stored = _stored(terms)
    n, m, low, high = len(lo), stored.mean(), lo.mean(), hi.mean()
    used = 0.0
    if delta and all(t[2] for t in terms) and any(t[1] for t in terms):
        a, ha, _ = terms[0]
        if len(terms) == 1:
            below = above = _tail(n * ha**2 / 3, delta) / n
        else:
            d, hd, _ = terms[1]
            floor, top = d - hd, np.abs(a) + ha
            if floor.min() > hd:
                part = delta / (bool(ha) + bool(hd))
                noise = _tail((ha**2 / 3 / d**2).sum(), part) / n if ha else 0.0
                gap = top * hd / (floor**2 - hd**2)
                noise += _tail((gap**2).sum(), part) / n if hd else 0.0
                bias = (top * hd**2 / (3 * floor * (floor**2 - hd**2))).mean()
                positive = (a - ha).min() >= 0  # then the bias can only be upwards
                below, above = noise + bias, noise + (0.0 if positive else bias)
            else:
                below = above = np.inf
        if max(m - below, low) > low or min(m + above, high) < high:
            low, high, used = max(m - below, low), min(m + above, high), delta
    return Interval(float(m), float(low), float(high), used)


def _tail(proxy, delta):
    """Two-sided bound for a sum with this sub-Gaussian variance proxy."""
    return np.sqrt(2 * np.log(2 / delta) * proxy)


def quantile(cell, expression, q, region="cell"):
    """The k-th smallest value, k = ceil(q n). Certain, because order statistics follow the voxel ranges."""
    terms = _terms(cell, expression, region)
    lo, hi = _range(terms, cell)
    if not 0 <= q <= 1:
        raise ValueError("q must be between 0 and 1")
    k = max(int(np.ceil(q * len(lo))) - 1, 0)
    return Interval(*(float(np.partition(v, k)[k]) for v in (_stored(terms), lo, hi)))


def fraction_above(cell, expression, threshold, region="cell"):
    """Share of voxels above a threshold. Certain."""
    terms = _terms(cell, expression, region)
    lo, hi = _range(terms, cell)
    return Interval(*(float((v > threshold).mean()) for v in (_stored(terms), lo, hi)))


def correlation(cell, first, second, region="cell", delta=1e-6):
    """Pearson correlation of two channels, corrected for the known variance that dither adds."""
    _check_delta(delta, zero=False)
    (x, hx, okx), (y, hy, oky) = (_channel(cell, n, region) for n in (first, second))
    if first == second or not (okx and oky):
        raise ValueError("correlation needs two different channels, each stored exactly or with dither")
    if not hx and not hy:
        r = float(np.corrcoef(x, y)[0, 1])
        return Interval(r, r, r)
    n, part = len(x), delta / 8
    mx, my = (_tail(n * h**2 / 3, part) / n for h in (hx, hy))      # error of each mean
    x, y = x - x.mean(), y - y.mean()
    bx, by = np.abs(x) + hx + mx, np.abs(y) + hy + my               # largest true deviation from the true mean

    def variance(v, h, m, b):
        if not h:
            return (v * v).mean(), (v * v).mean(), (v * v).mean()
        s = (v * v).mean() - h**2 / 3
        t = _tail(4 * h**2 / 3 * (b * b).sum(), part) / n + _tail(n * h**4 / 4, part) / n
        return s, s - t, s + t + m**2

    sx, lx, ux = variance(x, hx, mx, bx)
    sy, ly, uy = variance(y, hy, my, by)
    c = (x * y).mean()
    t = _tail(hy**2 / 3 * ((np.abs(x) + mx) ** 2).sum(), part) / n + _tail(hx**2 / 3 * (by * by).sum(), part) / n + mx * my
    if min(lx, ly) <= 0:
        return Interval(float("nan"), -1.0, 1.0)  # a channel that may be constant has no settled correlation
    corners = [k / np.sqrt(v) for k in (c - t, c + t) for v in (lx * ly, ux * uy)]
    return Interval(float(np.clip(c / np.sqrt(sx * sy), -1, 1)), float(max(min(corners), -1)), float(min(max(corners), 1)), delta)


def compare(first, second):
    """Carry the intervals of many cells to a comparison of two groups.

    Returns the difference in means (first minus second), Cliff's delta, and the share of pairs whose order is settled.
    All intervals hold together, except with probability at most the sum of the cells' deltas.
    """
    if not len(first) or not len(second):
        raise ValueError("both groups need at least one cell")
    a, b = (np.array([(i.estimate, i.low, i.high) for i in g]) for g in (first, second))
    if not np.isfinite(np.r_[a, b]).all():
        raise ValueError("every interval must be finite")
    delta = min(1.0, sum(i.delta for g in (first, second) for i in g))

    def cliff(p, q):
        q = np.sort(q)
        return float((np.searchsorted(q, p, "left") - (len(q) - np.searchsorted(q, p, "right"))).sum() / (len(p) * len(q)))

    e, lo, hi = 0, 1, 2
    low, high = cliff(a[:, lo], b[:, hi]), cliff(a[:, hi], b[:, lo])
    apart = (a[:, lo][:, None] > b[:, hi]) | (a[:, hi][:, None] < b[:, lo])
    return {"difference": Interval(float(a[:, e].mean() - b[:, e].mean()), float(a[:, lo].mean() - b[:, hi].mean()),
                                   float(a[:, hi].mean() - b[:, lo].mean()), delta),
            "cliffs_delta": Interval(cliff(a[:, e], b[:, e]), low, high, delta), "pairs_settled": float(apart.mean())}


def redither(cell, steps):
    """The cell as it would be read back if its images were stored with these steps."""
    at = np.flatnonzero(cell.support)
    images, keys = dict(cell.images), dict(cell.keys)
    for name, step in steps.items():
        if not (np.isfinite(step) and step > 0):
            raise ValueError(f"the step of {name} must be positive")
        if cell.steps.get(name):
            raise ValueError(f"{cell.id}: {name} is already rounded; start from exact images")
        keys[name] = key_for(cell.id, cell.source_sha256, name)
        v = np.full(cell.shape, np.nan)
        v[cell.support] = restore(quantize(cell.images[name][cell.support], step, keys[name], at), step, keys[name], at)
        images[name] = v
    return replace(cell, images=images, steps={**cell.steps, **steps}, keys=keys)


def plan_steps(cells, tolerances, region="cell", delta=1e-6, ladder=tuple(2.0**k for k in range(-4, 9))):
    """Coarsest steps that keep the mean of each expression within a relative tolerance in every pilot cell.

    `tolerances` is for example {"acceptor/donor": 0.001}. The certificate covers only the means named here; texture
    features need their own check. Among allowed pairs of steps, the one that saves most bits per voxel is chosen.
    """
    cells, best = list(cells), {}
    if not cells or not tolerances:
        raise ValueError("give at least one pilot cell and one tolerance")

    def allowed(expression, tolerance, steps):
        for c in cells:
            try:
                i = mean(redither(c, steps), expression, region, delta)
            except ValueError:
                return False
            if max(i.high - i.estimate, i.estimate - i.low) > tolerance * abs(i.estimate):
                return False
        return True

    for expression, tolerance in tolerances.items():
        names = [n.strip() for n in expression.split("/")]
        options = sorted(product(ladder, repeat=len(names)), key=lambda s: (-sum(np.log2(s)), max(s)))
        found = next((o for o in options if allowed(expression, tolerance, dict(zip(names, o)))), None)
        if found is None:
            raise ValueError(f"no step in the ladder keeps {expression} within {tolerance:g}")
        for n, s in zip(names, found):
            best[n] = min(s, best.get(n, s))
    for expression, tolerance in tolerances.items():  # a channel shared by several expressions may have changed
        if not allowed(expression, tolerance, {n.strip(): best[n.strip()] for n in expression.split("/")}):
            raise ValueError(f"no common steps found for {expression}")
    return best
