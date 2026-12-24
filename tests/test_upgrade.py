"""`omegacen upgrade`: files of an earlier format are written again from their sources, and nothing is lost."""
import json
import shutil
import unittest
from unittest import mock

import numpy as np

import omegacen as oc
from omegacen.cli import main
from omegacen.pipeline import audit, upgrade
from test_omegacen import PipelineBase, make_capsule


class Upgrade(PipelineBase):
    def old_run(self):
        with mock.patch("omegacen.__version__", "0.2.0"):  # files written before 0.3.0 count as outdated
            return self.run_it()

    def upgrade(self):
        self.lines = []
        return upgrade(self.config, self.lines.append)

    def names(self):
        return sorted(p.name for p in (self.tmp / "packs/master").glob("*.h5"))

    def test_old_files_are_replaced_and_new_ones_left_alone(self):
        make_capsule(self.inbox / "a", 1, 1)
        make_capsule(self.inbox / "b", 2, 2)
        self.old_run()
        (old,) = self.names()
        make_capsule(self.inbox / "c", 3, 3)
        self.run_it()
        (new,) = set(self.names()) - {old}
        self.assertEqual(self.upgrade(), {"upgraded": 1, "kept": 0})
        self.assertNotIn(old, self.names())
        self.assertIn(new, self.names())
        self.assertTrue((self.tmp / "packs/master/retired" / old).is_file())
        self.assertEqual(sorted(p.name for p in (self.tmp / "packs/compact").glob("*.h5")), self.names())
        with oc.Master(self.tmp / "packs/master") as m:
            self.assertEqual(len(m), 3)
            for folder in "abc":
                c = oc.read_capsule(self.inbox / folder)
                self.assertEqual(oc.verify_cell(c, m[c.id]), [])
            self.assertFalse(any(__import__("omegacen.pipeline", fromlist=["x"]).outdated(p) for p in m.parts))
        self.assertEqual(audit(self.config, lambda _: None), 0)
        events = [e["event"] for e in self.ledger()]
        self.assertEqual((events.count("retired"), events.count("upgraded")), (1, 2))
        self.assertEqual({e["replaces"] for e in self.ledger() if e["event"] == "upgraded"}, {old})
        # nothing is left to do, for either command
        self.assertEqual(self.upgrade(), {"upgraded": 0, "kept": 0})
        self.assertEqual(self.run_it(), {"collapsed": 0, "rejected": 0, "skipped": 3})
        self.assertEqual(audit(self.config, lambda _: None), 0)

    def test_file_is_kept_when_its_source_is_gone(self):
        make_capsule(self.inbox / "a", 1, 1)
        self.old_run()
        before = self.names()
        shutil.rmtree(self.inbox / "a")
        self.assertEqual(self.upgrade(), {"upgraded": 0, "kept": 1})
        self.assertIn("no longer there", " ".join(self.lines))
        self.assertEqual(self.names(), before)
        self.assertEqual(audit(self.config, lambda _: None), 0)
        self.assertEqual(main(["upgrade", "--config", str(self.config)]), 1)

    def test_file_is_kept_when_its_source_has_changed(self):
        folder = make_capsule(self.inbox / "a", 1, 1)
        self.old_run()
        before, ledger = self.names(), (self.tmp / "registry/lineage.jsonl").read_bytes()
        (folder / "manifest.json").unlink()
        raw = np.load(folder / "images/raw_cell_crop_czyx.npy")
        raw[0, 0, 0, 0] += 1
        np.save(folder / "images/raw_cell_crop_czyx.npy", raw)
        self.assertEqual(self.upgrade(), {"upgraded": 0, "kept": 1})
        self.assertIn("has changed", " ".join(self.lines))
        self.assertEqual(self.names(), before)
        self.assertEqual((self.tmp / "registry/lineage.jsonl").read_bytes(), ledger)
        self.assertFalse(list((self.tmp / "packs/master").glob(".staging-*")))

    def test_a_crash_after_the_old_file_left_is_repaired_by_run(self):
        make_capsule(self.inbox / "a", 1, 1)
        self.old_run()
        (old,) = self.names()
        real = __import__("os").replace

        def crash(src, dst):
            real(src, dst)
            if "retired" in str(dst):
                raise KeyboardInterrupt
        with mock.patch("omegacen.pipeline.os.replace", crash), self.assertRaises(KeyboardInterrupt):
            self.upgrade()
        self.assertEqual(self.names(), [])
        self.assertEqual(self.run_it()["collapsed"], 1)
        self.assertEqual(audit(self.config, lambda _: None), 0)
        self.assertTrue((self.tmp / "packs/master/retired" / old).is_file())

    def test_a_crash_before_the_old_file_left_is_repaired_by_run(self):
        make_capsule(self.inbox / "a", 1, 1)
        self.old_run()
        before = self.names()

        def crash(src, dst):
            raise KeyboardInterrupt
        with mock.patch("omegacen.pipeline.os.replace", crash), self.assertRaises(KeyboardInterrupt):
            self.upgrade()
        self.assertEqual(self.names(), before)
        self.assertEqual(audit(self.config, lambda _: None), 1)  # retired in the lineage, yet still in the master
        self.assertEqual(self.run_it()["collapsed"], 0)
        self.assertEqual(audit(self.config, lambda _: None), 0)
        self.assertEqual(self.upgrade(), {"upgraded": 1, "kept": 0})
        self.assertEqual(audit(self.config, lambda _: None), 0)


if __name__ == "__main__":
    unittest.main()
