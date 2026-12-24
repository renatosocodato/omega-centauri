import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

import omegacen as oc
from omegacen import certify as ct
from omegacen.dither import uniform

SLACK = 1e-9


def images(rng, n=(3, 24, 24)):
    """Images chosen to be awkward for rounding: half steps, constants, dim, skewed, structured, linked channels."""
    g = np.indices(n).sum(0).astype(float)
    base = {"half_steps": np.full(n, 40.5), "whole": np.full(n, 40.0), "ramp": 20 + g / 7, "checker": 20 + 8.0 * (g % 2),
            "skewed": 17 + rng.lognormal(3, 1, n), "poisson": 17.0 + rng.poisson(30, n), "bright": rng.uniform(500, 60000, n)}
    names = list(base)
    for i, k in enumerate(names):
        a, d = base[k], base[names[(i * 3 + 1) % len(names)]]
        yield k, {"a": a.astype("f4"), "d": d.astype("f4"), "e": (0.7 * a + 0.3 * d + rng.normal(0, 1, n)).astype("f4")}


def cell(im, name="c", source=""):
    shape = im["a"].shape
    mask = np.zeros(shape, bool)
    mask[:, 2:-3, 3:-2] = True
    return oc.Cell(id=name, images=im, support=np.ones(shape, bool), masks={"cell": mask}, source_sha256=source)


class Dither(unittest.TestCase):
    def test_reference_values(self):  # the R and Julia readers must give the same numbers
        np.testing.assert_allclose(uniform((1, 2), [0, 1, 2]), [-0.2028149198740721, 0.4448228434193879, -0.19531691272277385], atol=1e-7)

    def test_errors_ignore_the_image(self):
        for name, im in images(np.random.default_rng(0), (8, 64, 64)):
            c = cell(im)
            for step in (1, 16):
                e = (ct.redither(c, {"a": step}).images["a"] - im["a"].astype("f8")).ravel() / step
                n = len(e)
                self.assertLessEqual(np.abs(e).max(), 0.5 + 1e-9)
                self.assertLess(abs(e.mean()) * np.sqrt(12 * n), 5, name)
                self.assertLess(abs((e**2).mean() * 12 - 1) * np.sqrt(n), 5, name)
                if im["a"].std():
                    self.assertLess(abs(np.corrcoef(e, im["a"].ravel())[0, 1]) * np.sqrt(n), 5, name)


class Certificates(unittest.TestCase):
    def test_truth_is_inside(self):
        """With a large delta the bounds are at their tightest, so an error in the mathematics would show as misses."""
        rng, delta, repeats = np.random.default_rng(1), 0.05, 150
        for name, im in images(rng):
            c = cell(im)
            m = c.masks["cell"]
            a, d, e = (im[k][m].astype("f8") for k in "ade")
            truth = {"a": a.mean(), "a/d": (a / d).mean(), "r": np.corrcoef(a, e)[0, 1] if a.std() else None,
                     "q": np.sort(a / d)[int(np.ceil(0.9 * len(a))) - 1], "f": (a / d > 1).mean()}
            for step in (1, 8):
                misses = dict.fromkeys(truth, 0)
                for k in range(repeats):
                    s = ct.redither(replace(c, source_sha256=str(k)), {"a": step, "d": step, "e": step})
                    got = {"a": ct.mean(s, "a", delta=delta), "a/d": ct.mean(s, "a/d", delta=delta),
                           "q": ct.quantile(s, "a/d", 0.9), "f": ct.fraction_above(s, "a/d", 1)}
                    if truth["r"] is not None:
                        got["r"] = ct.correlation(s, "a", "e", delta=delta)
                    for key, i in got.items():
                        inside = i.low - SLACK * abs(i.low) - SLACK <= truth[key] <= i.high + SLACK * abs(i.high) + SLACK
                        misses[key] += not inside
                        self.assertLessEqual(i.low, i.high)
                for key, count in misses.items():
                    self.assertLessEqual(count, 0 if key in "qf" else repeats * delta, f"{name} {key} step {step}")

    def test_plain_rounding_gets_only_certain_bounds(self):
        im = next(images(np.random.default_rng(2)))[1]
        c = cell(im)
        rounded = {k: (np.rint(v / 4) * 4).astype("f4") for k, v in im.items()}
        s = replace(c, images=rounded, steps=dict.fromkeys(im, 4.0))
        i = ct.mean(s, "a/d")
        self.assertEqual(i.delta, 0)
        m = c.masks["cell"]
        self.assertTrue(i.low <= (im["a"][m].astype("f8") / im["d"][m]).mean() <= i.high)
        with self.assertRaisesRegex(ValueError, "dither"):
            ct.correlation(s, "a", "d")

    def test_tightens_with_region_size(self):
        width = []
        for n in ((2, 30, 30), (8, 120, 120)):
            im = {k: np.full(n, 100.0, "f4") for k in "ade"}
            width.append(ct.mean(ct.redither(cell(im), {"a": 4, "d": 4}), "a/d").halfwidth)
        self.assertGreater(width[0] / width[1], 4)

    def test_dark_denominator_is_refused(self):
        im = {k: np.full((2, 20, 20), 3.0, "f4") for k in "ade"}
        with self.assertRaisesRegex(ValueError, "denominator"):
            ct.mean(ct.redither(cell(im), {"a": 8, "d": 8}), "a/d")

    def test_groups(self):
        I = ct.Interval
        out = ct.compare([I(3, 2.5, 3.5, 1e-6), I(4, 3.6, 4.4, 1e-6)], [I(1, 0.5, 1.5), I(2, 1.4, 2.6)])
        self.assertAlmostEqual(out["difference"].estimate, 2)
        self.assertAlmostEqual(out["difference"].low, 3.05 - 2.05)
        self.assertEqual((out["cliffs_delta"].estimate, out["cliffs_delta"].low, out["cliffs_delta"].high), (1, 0.5, 1))
        self.assertEqual(out["pairs_settled"], 0.75)
        self.assertAlmostEqual(out["difference"].delta, 2e-6)
        rng = np.random.default_rng(3)
        for _ in range(200):  # any true values inside the intervals give a result inside the group intervals
            t = [np.sort(rng.integers(0, 6, (rng.integers(1, 6), 3)), 1) for _ in range(2)]
            out = ct.compare(*[[I(v[1], v[0], v[2]) for v in g] for g in t])
            x, y = (rng.integers(g[:, 0], g[:, 2] + 1) for g in t)
            d = np.sign(x[:, None] - y).mean()
            self.assertTrue(out["cliffs_delta"].low <= d <= out["cliffs_delta"].high)
            self.assertTrue(out["difference"].low - 1e-12 <= x.mean() - y.mean() <= out["difference"].high + 1e-12)

    def test_plan_meets_its_tolerance_and_is_not_wasteful(self):
        rng = np.random.default_rng(4)
        cells = [cell({k: (300 + rng.poisson(200, (4, 40, 40))).astype("f4") for k in "ade"}, str(i)) for i in range(3)]
        steps = ct.plan_steps(cells, {"a/d": 0.005})
        width = lambda st: max(abs(b - i.estimate) / i.estimate for c in cells for i in [ct.mean(ct.redither(c, st), "a/d")] for b in (i.low, i.high))
        self.assertLessEqual(width(steps), 0.005)
        self.assertGreater(width({k: 2 * v for k, v in steps.items()}), 0.005)
        with self.assertRaisesRegex(ValueError, "no step"):
            ct.plan_steps(cells, {"a/d": 1e-9})


class Files(unittest.TestCase):
    def test_dither_survives_file_and_compact_copy(self):
        im = dict(images(np.random.default_rng(5)))["bright"]
        c = ct.redither(cell(im), {"a": 0.0625, "d": 1.0})
        c.images["a"] = c.images["a"].astype("f4")
        with tempfile.TemporaryDirectory() as t:
            oc.write_part(Path(t) / "m.h5", [c])
            with oc.Part(Path(t) / "m.h5") as p:
                m = p.read("c")
                oc.write_part(Path(t) / "c.h5", [oc.compact(m, 1)], profile="compact")
            with oc.Part(Path(t) / "c.h5") as p:
                s = p.read("c")
            self.assertLess(s.support.sum(), m.support.sum())
            for k in "ad":  # a second generation adds no error
                np.testing.assert_array_equal(s.images[k][s.support], m.images[k][s.support])
                self.assertEqual(s.keys[k], c.keys[k])
            self.assertEqual(ct.mean(s, "a/d"), ct.mean(m, "a/d"))


if __name__ == "__main__":
    unittest.main()
