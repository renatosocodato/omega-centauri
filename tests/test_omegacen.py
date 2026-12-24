"""Run from the package folder: python -m unittest discover tests"""
import csv
import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import omegacen as oc
from omegacen.capsule import shell
from omegacen.cli import main
from omegacen.pipeline import audit, run_pipeline

SPACING = [0.5, 0.2, 0.2]


def make_capsule(folder, cell=1, seed=0, shape=(4, 20, 26), csv_only=False, features=("a", "b")):
    """A small synthetic capsule with the same layout as a real one."""
    rng, folder = np.random.default_rng(seed), Path(folder)
    for d in ("images", "matrices", "features/shells", "docs"):
        (folder / d).mkdir(parents=True)
    z, y, x = np.indices(shape)
    mask = (y - 9) ** 2 / 40 + (x - 13) ** 2 / 90 < 1
    texture = (y - 9) ** 2 / 30 + (x - 13) ** 2 / 75 < 1
    raw = rng.poisson(100 + 900 * mask, (4,) + shape).astype("u2")
    proc = (raw * rng.uniform(0.9, 1.1, (4,) + shape)).astype("f4")
    if csv_only:
        proc = np.array([float("%.6g" % v) for v in proc.ravel()], "f4").reshape(proc.shape)
        with (folder / "matrices/processed_cell_crop_xyz_c.csv").open("w") as h:
            h.write("x,y,z,c,value\n")
            h.writelines(f"{i[3]},{i[2]},{i[1]},{i[0] + 1},{v:.6g}\n" for i, v in np.ndenumerate(proc))
    else:
        np.save(folder / "images/processed_cell_crop_czyx.npy", proc)
        np.save(folder / "images/raw_cell_crop_czyx.npy", raw)
        np.savez(folder / "images/shell_masks_zyx.npz", **{"w0.5um": shell(mask, SPACING, 0.5)})
    np.save(folder / "images/mask_cell_zyx.npy", mask.astype("u1"))
    np.save(folder / "images/mask_radiomics_eroded_zyx.npy", texture.astype("u1"))
    (folder / "images/preview.png").write_bytes(b"png")
    settings = {"cell": {"plate_id": "ID1_Rac1_1.2", "well": "r01c02", "field": 3, "cell_id": cell, "crop_shape_czyx": [4, *shape],
                         "channel_roles_1based": {"donor": 1, "acceptor": 2, "reporter": 3, "actin": 4},
                         "spacing_zyx_um": SPACING, "crop_bounds_xyxy": [50, 60, 76, 80]},
                "quantifier_settings": {"valid_range": [0.0, 4.0]},
                "provisional_calibration": {"record": {"method": "multiplicative", "scale": 1.0, "linear_scale": 1.0, "cofactor": 9.7}}}
    (folder / "features/settings_and_provenance.json").write_text(json.dumps(settings))
    (folder / "features/all_measurements.csv").write_text("block,feature,value\n" + "".join(f"s,{f},{rng.normal()}\n" for f in features))
    (folder / "features/shells/shell_1um_measurements.csv").write_text("block,feature,value\ns,a,3.5\n")
    (folder / "docs/shared.md").write_text("the same text in every capsule\n" * 50)
    files = {f.relative_to(folder).as_posix(): {"sha256": hashlib.sha256(f.read_bytes()).hexdigest()} for f in folder.rglob("*") if f.is_file()}
    (folder / "manifest.json").write_text(json.dumps({"files": files}))
    return folder


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)


class Store(Base):
    def test_master_keeps_everything(self):
        cells = [oc.read_capsule(make_capsule(self.tmp / str(i), i, i, (4, 20 + i, 26))) for i in range(3)]
        oc.write_part(self.tmp / "m.h5", cells)
        with oc.Part(self.tmp / "m.h5") as p:
            for c in cells:
                got = p.read(c.id)
                self.assertEqual(oc.verify_cell(c, got), [])
                np.testing.assert_array_equal(got.images["raw_donor"], c.images["raw_donor"])
                self.assertEqual(got.images["raw_donor"].dtype, np.uint16)
                self.assertEqual(got.documents["docs/shared.md"], c.documents["docs/shared.md"])
            self.assertEqual(len(p.h["documents/link_cell"]) - len(p.h["documents/sha256"]) >= 4, True)  # shared text stored once
        self.assertEqual(cells[0].omitted, ["images/preview.png"])

    def test_exact_mode_and_derived_images(self):
        c = oc.read_capsule(make_capsule(self.tmp / "c"), exact=True)
        oc.write_part(self.tmp / "e.h5", [c])
        with oc.Part(self.tmp / "e.h5") as p:
            got = p.read(c.id)
        for k in c.images:
            np.testing.assert_array_equal(got.images[k], c.images[k])
        for k, v in oc.derive(c).items():
            np.testing.assert_array_equal(oc.derive(got)[k], v)

    def test_verification_detects_each_kind_of_change(self):
        make = lambda: oc.read_capsule(make_capsule(self.tmp / "c"))
        a = make()
        oc.write_part(self.tmp / "m.h5", [a])
        with oc.Part(self.tmp / "m.h5") as p:
            stored = p.read(a.id)
        for change in (lambda c: c.images["raw_actin"].__setitem__((0, 0, 0), 1), lambda c: c.images["actin"].__setitem__((0, 0, 0), 5),
                       lambda c: c.masks["cell"].__setitem__((0, 0, 0), True), lambda c: c.features.update(a=99.0),
                       lambda c: c.documents.update({"docs/shared.md": b"x"})):
            shutil.rmtree(self.tmp / "c")
            c = make()
            change(c)
            self.assertTrue(oc.verify_cell(c, stored))

    def test_compact_missing_is_nan_and_covers_mask(self):
        c = oc.read_capsule(make_capsule(self.tmp / "c"))
        oc.write_part(self.tmp / "c.h5", [oc.compact(c)], profile="compact")
        with oc.Part(self.tmp / "c.h5") as p:
            got = p.read(c.id)
        self.assertTrue(np.isnan(got.images["donor"][~got.support]).all() and (~got.support).any())
        self.assertTrue(got.support[c.masks["cell"]].all())
        self.assertNotIn("raw_donor", got.images)

    def test_no_overwrite_no_partial_file(self):
        c = oc.read_capsule(make_capsule(self.tmp / "c"))
        oc.write_part(self.tmp / "m.h5", [c])
        with self.assertRaises(FileExistsError):
            oc.write_part(self.tmp / "m.h5", [c])
        with self.assertRaises(ValueError):
            oc.write_part(self.tmp / "n.h5", [c, c])
        self.assertEqual([f.name for f in self.tmp.iterdir() if f.is_file()], ["m.h5"])


class Sources(Base):
    def test_csv_only_capsule_equals_arrays(self):
        folder = make_capsule(self.tmp / "c", csv_only=True)
        c = oc.read_capsule(folder)
        t = np.loadtxt(folder / "matrices/processed_cell_crop_xyz_c.csv", delimiter=",", skiprows=1)
        for x, y, z, ch, v in t[::97]:
            self.assertEqual(c.images[("donor", "acceptor", "reporter", "actin")[int(ch) - 1]][int(z), int(y), int(x)], np.float32(v))

    def test_incomplete_csv_is_refused(self):
        folder = make_capsule(self.tmp / "c", csv_only=True)
        (folder / "manifest.json").unlink()
        f = folder / "matrices/processed_cell_crop_xyz_c.csv"
        f.write_text("\n".join(f.read_text().splitlines()[:-1]))
        with self.assertRaisesRegex(ValueError, "every voxel exactly once"):
            oc.read_capsule(folder)

    def test_long_table_with_many_cells(self):
        rows = [(m, c, x, y, z, 1000 * z + 100 * y + x) for m in ("M1", "M2") for c in ("001", "002")
                for z in range(2, 5) for y in range(7) for x in range(11) if c == "001" or (x + y + z) % 3 == 0]
        np.random.default_rng(0).shuffle(rows)
        with (self.tmp / "t.csv").open("w") as h:
            csv.writer(h).writerows([("mouse", "cell", "x", "y", "z", "I"), *rows])
        cells = list(oc.read_table(self.tmp / "t.csv", values=["I"], key=["mouse", "cell"], dtype="uint16"))
        oc.write_part(self.tmp / "t.h5", cells)
        with oc.Part(self.tmp / "t.h5") as p:
            self.assertEqual(sorted(p.ids), ["t_M1_001", "t_M1_002", "t_M2_001", "t_M2_002"])
            for i in p.ids:
                c = p.read(i)
                z, y, x = np.nonzero(c.support)
                o = c.origin_zyx
                got = sorted(zip(x + o[2], y + o[1], z + o[0], c.images["I"][c.support]))
                self.assertEqual(got, sorted(tuple(map(int, r[2:])) for r in rows if f"t_{r[0]}_{r[1]}" == i))

    def test_bad_tables_are_refused(self):
        for text, why in (("x,y,z,value\n0,0,0,1\n0,0,0,2\n", "repeated voxel"), ("x,y,z,value\n0,0,0,1.5\n", "do not fit"),
                          ("x,y,z,value\n0.3,0,0,1\n", "voxel indices"), ("x,y,z,value,extra\n0,0,0,1,2\n", "would be lost"),
                          ("x,y,z,value\n0,0,0,\n", "missing values")):
            (self.tmp / "b.csv").write_text(text)
            with self.assertRaisesRegex(ValueError, why):
                list(oc.read_table(self.tmp / "b.csv", dtype="uint16"))


class PipelineBase(Base):
    def setUp(self):
        super().setUp()
        self.config = self.tmp / "omegacen.toml"
        self.assertEqual(main(["init", "--config", str(self.config)]), 0)
        self.inbox = self.tmp / "incoming"
        self.inbox.mkdir()

    def run_it(self):
        self.lines = []
        return run_pipeline(self.config, self.lines.append)

    def ledger(self):
        return [json.loads(x) for x in (self.tmp / "registry/lineage.jsonl").read_text().splitlines()]

    def zip(self, folder, name):
        with zipfile.ZipFile(self.inbox / name, "w") as z:
            for f in folder.rglob("*"):
                if f.is_file():
                    z.write(f, "cap/" + str(f.relative_to(folder)))

    def set(self, old, new):
        text = self.config.read_text()
        self.assertIn(old, text)
        self.config.write_text(text.replace(old, new))


class Pipeline(PipelineBase):
    def test_new_cells_only_and_lineage(self):
        self.zip(make_capsule(self.tmp / "z1", 1), "one.zip")
        make_capsule(self.inbox / "two", 2, 2, csv_only=True)  # no raw channels: goes to its own file
        make_capsule(self.inbox / "three", 3, 3, features=("a", "c"))
        self.assertEqual(self.run_it(), {"collapsed": 3, "rejected": 0, "skipped": 0})
        self.assertEqual(self.run_it(), {"collapsed": 0, "rejected": 0, "skipped": 3})
        make_capsule(self.inbox / "four", 4, 4)
        self.assertEqual(self.run_it()["collapsed"], 1)
        with oc.Master(self.tmp / "packs/master") as m, oc.Master(self.tmp / "packs/compact") as s:
            self.assertEqual(len(m), 4)
            self.assertEqual(set(m.ids), set(s.ids))
            ids, names, table = m.features()
            self.assertEqual(names.count("c"), 1)
            self.assertTrue(np.isnan(table[ids.index("rac1_1.2_r01c02_f3_c1"), names.index("c")]))
        e = [x for x in self.ledger() if x["event"] == "collapsed"]
        self.assertEqual(len(e), 4)
        self.assertEqual(e[0]["not_stored"], ["images/preview.png"])
        self.assertEqual(audit(self.config, lambda _: None), 0)

    def test_bad_inputs_do_not_stop_good_ones(self):
        make_capsule(self.inbox / "good", 1)
        bad = make_capsule(self.inbox / "bad", 2, 2)
        (bad / "docs/shared.md").write_text("changed")
        with zipfile.ZipFile(self.inbox / "evil.zip", "w") as z:
            z.writestr("../evil.txt", "x")
        (self.inbox / "broken.zip").write_bytes(b"not a zip")
        self.assertEqual(self.run_it(), {"collapsed": 1, "rejected": 3, "skipped": 0})
        self.assertFalse(list(self.tmp.rglob("evil.txt")))
        reasons = " ".join(e["reason"] for e in self.ledger() if e["event"] == "rejected")
        self.assertIn("file changed since the manifest", reasons)
        self.assertIn("unsafe path", reasons)
        self.assertEqual(main(["run", "--config", str(self.config)]), 1)

    def test_repeats_and_conflicts(self):
        first = make_capsule(self.inbox / "a", 1)
        self.run_it()
        shutil.copytree(first, self.inbox / "same_again")
        make_capsule(self.inbox / "other_version", 1, seed=9)
        make_capsule(self.inbox / "new", 5, 5)
        self.assertEqual(self.run_it(), {"collapsed": 1, "rejected": 1, "skipped": 2})
        self.assertTrue(any("different version" in x for x in self.lines))

    def test_same_cell_in_two_parallel_batches(self):
        self.set("cells_per_file = 2000", "cells_per_file = 1")
        self.set("workers = 1", "workers = 2")
        a = make_capsule(self.inbox / "a", 1)
        shutil.copytree(a, self.inbox / "b")
        make_capsule(self.inbox / "c", 2, 2)
        self.assertEqual(self.run_it(), {"collapsed": 2, "rejected": 0, "skipped": 1})
        with oc.Master(self.tmp / "packs/master") as m:
            self.assertEqual(len(m), 2)

    def test_repeated_conflicts_between_workers_end(self):
        """One input holds A, B and C while other workers publish A and then B."""
        self.set("cells_per_file = 2000", "cells_per_file = 1")
        self.set("workers = 1", "workers = 3")
        folders = [make_capsule(self.tmp / f"src/{n}", i, i) for i, n in enumerate("ABC")]
        for n, f in zip("ab", folders):
            shutil.copytree(f, self.inbox / n)
        with zipfile.ZipFile(self.inbox / "all.zip", "w") as z:
            for folder in folders:
                for f in folder.rglob("*"):
                    if f.is_file():
                        z.write(f, f"{folder.name}/{f.relative_to(folder)}")
        order, finished = ["a", "all.zip", "b"], []

        class Pool:  # runs each job at once, so that only the order of publication is controlled
            def __init__(self, _):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def submit(self, f, batch, *args):
                out = f(batch, *args)
                return Job(batch[0].name, out)

        class Job:
            def __init__(self, name, out):
                self.name, self.result = name, lambda: out

        def wait(active, **_):
            self.assertLess(len(finished), 20, "the run does not end")
            want = order[len(finished)] if len(finished) < len(order) else None
            job = next((j for j in active if j.name == want), next(iter(active)))
            finished.append(job.name)
            return SimpleNamespace(done=[job])

        with mock.patch("omegacen.pipeline.ProcessPoolExecutor", Pool), mock.patch("omegacen.pipeline.wait", wait):
            self.assertEqual(self.run_it()["collapsed"], 3)
        with oc.Master(self.tmp / "packs/master") as m:
            self.assertEqual(len(m), 3)

    def test_inputs_after_a_mixed_one_are_not_lost(self):
        raw, plain = make_capsule(self.tmp / "s/raw", 1), make_capsule(self.tmp / "s/plain", 2, 2, csv_only=True)
        with zipfile.ZipFile(self.inbox / "a_mixed.zip", "w") as z:  # cells with and without raw channels
            for folder in (raw, plain):
                for f in folder.rglob("*"):
                    if f.is_file():
                        z.write(f, f"{folder.name}/{f.relative_to(folder)}")
        make_capsule(self.inbox / "b_raw", 3, 3)
        self.assertEqual(self.run_it(), {"collapsed": 1, "rejected": 1, "skipped": 0})

    def test_recovers_after_interruption(self):
        make_capsule(self.inbox / "a", 1)
        self.run_it()
        (self.tmp / "registry/lineage.jsonl").unlink()  # as if stopped before the lineage was written
        next((self.tmp / "packs/compact").glob("*.h5")).unlink()
        self.assertEqual(self.run_it()["collapsed"], 0)
        self.assertEqual(self.ledger()[0]["event"], "recovered")
        self.assertEqual(len(list((self.tmp / "packs/compact").glob("*.h5"))), 1)
        self.assertEqual(audit(self.config, lambda _: None), 0)

    def test_leftovers_of_a_killed_run_are_removed(self):
        make_capsule(self.inbox / "a", 1)
        left = self.tmp / "packs/master/.staging-old"
        left.mkdir(parents=True)
        (left / "x.h5").write_bytes(b"partial")
        self.assertEqual(self.run_it()["collapsed"], 1)
        self.assertFalse(left.exists())

    def test_steps_and_dither_settings(self):
        self.set("# [steps]\n# donor = 1", "[steps]\ndonor = 4")
        self.set("dither = true ", "dither = false ")
        make_capsule(self.inbox / "a", 1)
        self.run_it()
        with oc.Master(self.tmp / "packs/master") as m:
            c = m[m.ids[0]]
            self.assertEqual((c.steps["donor"], c.steps["acceptor"], c.keys), (4, 1, {}))
        self.set("donor = 4", "typo = 4")
        with self.assertRaisesRegex(ValueError, "unknown settings"):
            self.run_it()

    def test_audit_finds_damage(self):
        make_capsule(self.inbox / "a", 1)
        self.run_it()
        with next((self.tmp / "packs/master").glob("*.h5")).open("ab") as h:
            h.write(b"x")
        self.assertEqual(audit(self.config, lambda _: None), 1)

    def test_annotations_reach_the_catalog(self):
        self.set('annotations = ""', 'annotations = "notes.csv"')
        (self.tmp / "notes.csv").write_text("capsule_id,condition\nrac1_1.2_r01c02_f3_c1,control\n")
        make_capsule(self.inbox / "a", 1)
        make_capsule(self.inbox / "b", 2, 2)
        self.run_it()
        with (self.tmp / "registry/master_catalog.csv").open() as h:
            self.assertEqual({r["capsule_id"][-2:]: r["condition"] for r in csv.DictReader(h)}, {"c1": "control", "c2": ""})
        self.assertTrue(any("1 cells have no row" in x for x in self.lines))

    def test_plain_tables_and_extract(self):
        with self.config.open("a") as h:
            h.write('\n[table]\nvalues = ["I"]\nkey = ["cell"]\ndtype = "uint16"\n')
        (self.inbox / "t.csv").write_text("cell,x,y,z,I\nA,5,1,0,7\nA,6,1,0,9\nB,0,0,0,3\n")
        self.assertEqual(self.run_it()["collapsed"], 2)
        self.assertEqual(main(["extract", str(self.tmp / "packs/master"), "t_A", str(self.tmp / "out"), "--csv"]), 0)
        self.assertEqual((self.tmp / "out/t_A/voxels.csv").read_text().split(), ["x,y,z,I", "5,1,0,7", "6,1,0,9"])
        self.assertEqual(main(["certify", str(self.tmp / "packs/master"), "I"]), 0)
        self.assertEqual(main(["certify", str(self.tmp / "packs/master"), "I", "--region", "nucleus"]), 2)


if __name__ == "__main__":
    unittest.main()
