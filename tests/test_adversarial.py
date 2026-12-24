"""Attempts to break the package. Each case failed, or could have failed, in an earlier version."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

import h5py
import numpy as np

import omegacen as oc
from omegacen import certify as ct
from omegacen.cli import main
from omegacen.model import SETTINGS
from omegacen.pipeline import audit, read_ledger, run_pipeline
from test_omegacen import Base, PipelineBase, make_capsule


class Damage(Base):
    def test_no_changed_bit_goes_unnoticed(self):
        c = oc.read_capsule(make_capsule(self.tmp / "c"))
        raw = oc.write_part(self.tmp / "m.h5", [c]).read_bytes()
        rng, x, caught = np.random.default_rng(0), self.tmp / "x.h5", 0
        for k in range(600):
            b = bytearray(raw)
            b[rng.integers(len(b))] ^= 1 << int(rng.integers(8))
            x.write_bytes(b)
            try:
                with oc.Part(x) as p:
                    got = p.read(c.id)
                    self.assertEqual((oc.verify_cell(c, got), got.steps, got.keys, p.profile), ([], c.steps, c.keys, "master"))
            except (OSError, ValueError):
                caught += 1
        self.assertGreater(caught, 100)

    def test_cut_files(self):
        c = oc.read_capsule(make_capsule(self.tmp / "c"))
        raw = oc.write_part(self.tmp / "m.h5", [c]).read_bytes()
        for n in (0, 100, len(raw) // 2, len(raw) - 1000, len(raw) - 1):
            (self.tmp / "x.h5").write_bytes(raw[:n])
            with self.assertRaises((OSError, ValueError), msg=f"{n} of {len(raw)} bytes"):
                with oc.Part(self.tmp / "x.h5") as p:
                    p.read(c.id)


class Hostile(PipelineBase):
    """Each bad capsule is refused with a reason, and a good one beside it is still stored."""

    def refuse(self, change, reason):
        with self.subTest(reason):
            shutil.rmtree(self.inbox)
            shutil.rmtree(self.tmp / "packs", ignore_errors=True)
            (self.tmp / "registry/lineage.jsonl").unlink(missing_ok=True)
            make_capsule(self.inbox / "good", 9, 9)
            bad = make_capsule(self.inbox / "bad", 1)
            (bad / "manifest.json").unlink()
            change(bad)
            self.assertEqual(self.run_it(), {"collapsed": 1, "rejected": 1, "skipped": 0})
            self.assertRegex(" ".join(e["reason"] for e in self.ledger() if e["event"] == "rejected"), reason)

    def test_hostile_capsules(self):
        def settings(**cell):
            def change(f):
                j = json.loads((f / SETTINGS).read_text())
                for k, v in cell.items():
                    j["cell"][k] = {**j["cell"][k], **v} if isinstance(v, dict) else v
                (f / SETTINGS).write_text(json.dumps(j))
            return change

        def array(name, fn):
            return lambda f: np.save(f / name, fn(np.load(f / name)))

        def voxel(v):
            return array("images/processed_cell_crop_czyx.npy", lambda a: np.where(np.arange(a.size).reshape(a.shape) == 5, v, a))

        def line(text):
            def change(f):
                with (f / "features/all_measurements.csv").open("a") as h:
                    h.write(text)
            return change

        for change, reason in (
                (voxel(np.nan), "non-finite"), (voxel(np.inf), "non-finite"), (voxel(1e30), "too large"),
                (array("images/processed_cell_crop_czyx.npy", lambda a: a.astype("c8")), "unsupported type"),
                (settings(well="../../../evil"), "cell id"), (settings(well="a\nb"), "cell id"),
                (settings(channel_roles_1based={"donor": 0}), "roles"), (settings(channel_roles_1based={"donor": 2}), "roles"),
                (settings(channel_roles_1based={"donor": 5}), "roles"), (settings(spacing_zyx_um=[0, 0, 0]), "shell|spacing"),
                (array("images/mask_cell_zyx.npy", lambda a: a * 0), "mask"), (array("images/mask_cell_zyx.npy", lambda a: a * np.nan), "mask"),
                (line("s,a,77\n"), "repeated feature"), (line("s,q,oops\n"), "could not convert"), (line("s,q,1e300\n"), "too large for float32"),
                (lambda f: (f / SETTINGS).write_text("{"), "JSON"), (lambda f: os.symlink("/etc/hosts", f / "docs/link.md"), "links")):
            self.refuse(change, reason)

    def test_unforeseen_error_rejects_only_its_input(self):
        for i in range(5):
            make_capsule(self.inbox / f"c{i}", i, i)
        real = oc.verify_cell
        with mock.patch("omegacen.pipeline.verify_cell", lambda a, b: ["surprise"] if a.id.endswith("c3") else real(a, b)):
            self.assertEqual(self.run_it(), {"collapsed": 4, "rejected": 1, "skipped": 0})
        self.assertEqual(self.run_it(), {"collapsed": 1, "rejected": 0, "skipped": 4})

    def test_master_and_compact_must_be_apart(self):  # the compact copy used to replace the master
        make_capsule(self.inbox / "a", 1)
        text = self.config.read_text()
        for folder in ("packs/master", "packs/master/small", "packs"):
            self.config.write_text(text.replace('compact = "packs/compact"', f'compact = "{folder}"'))
            with self.assertRaisesRegex(ValueError, "separate"):
                self.run_it()

    def test_cut_lineage_is_repaired_and_damaged_lineage_is_refused(self):
        make_capsule(self.inbox / "a", 1)
        self.run_it()
        ledger = self.tmp / "registry/lineage.jsonl"
        ledger.write_bytes(ledger.read_bytes()[:-40])
        self.assertGreater(audit(self.config, lambda _: None), 0)
        make_capsule(self.inbox / "b", 2, 2)
        self.assertEqual(self.run_it()["rejected"], 0)
        self.assertEqual(audit(self.config, lambda _: None), 0)
        with oc.Master(self.tmp / "packs/master") as m:
            self.assertEqual(len(m), 2)
        ledger.write_text("garbage\n" + ledger.read_text())
        with self.assertRaisesRegex(ValueError, "line 1 is damaged"):
            self.run_it()

    def test_damaged_compact_copy_is_rebuilt(self):
        make_capsule(self.inbox / "a", 1)
        self.run_it()
        copy = next((self.tmp / "packs/compact").glob("*.h5"))
        copy.write_bytes(b"")
        self.assertEqual(audit(self.config, lambda _: None), 1)
        self.run_it()
        self.assertEqual(audit(self.config, lambda _: None), 0)

    def test_damaged_values_in_a_compact_copy_are_found(self):
        make_capsule(self.inbox / "a", 1)
        self.run_it()
        copy = next((self.tmp / "packs/compact").glob("*.h5"))
        with h5py.File(copy) as h:
            at = h["images/donor/values"].id.get_chunk_info(0).byte_offset
        data = bytearray(copy.read_bytes())
        data[at + 20] ^= 1
        copy.write_bytes(data)
        self.assertEqual(audit(self.config, lambda _: None), 1)
        copy.unlink()
        self.run_it()
        self.assertEqual(audit(self.config, lambda _: None), 0)

    def test_text_is_utf8_whatever_the_computer_prefers(self):
        make_capsule(self.inbox / "célula", 1)
        code = f"from omegacen.pipeline import run_pipeline; print(run_pipeline({str(self.config)!r}, lambda _: None))"
        for expected in ("'collapsed': 1", "'skipped': 1"):
            r = subprocess.run([sys.executable, "-X", "utf8=0", "-X", "warn_default_encoding", "-W", "error::EncodingWarning", "-c", code],
                               capture_output=True, text=True)
            self.assertIn(expected, r.stdout, r.stderr)
        self.assertIn("célula", (self.tmp / "registry/lineage.jsonl").read_text(encoding="utf-8"))

    def test_a_complete_but_unreadable_last_line_is_never_removed(self):
        make_capsule(self.inbox / "a", 1)
        self.run_it()
        ledger = self.tmp / "registry/lineage.jsonl"
        ledger.write_bytes(ledger.read_bytes() + '{"input": "célula"}\n'.encode("cp1252"))
        before = ledger.read_bytes()
        with self.assertRaisesRegex(ValueError, "damaged"):
            self.run_it()
        self.assertEqual(ledger.read_bytes(), before)

    def test_little_space_stops_before_writing(self):
        make_capsule(self.inbox / "a", 1)
        with mock.patch("omegacen.pipeline.shutil.disk_usage", lambda _: shutil._ntuple_diskusage(10, 10, 0)):
            with self.assertRaisesRegex(OSError, "not enough disk space"):
                self.run_it()
        self.assertEqual(self.run_it()["collapsed"], 1)

    def test_zip_larger_than_the_disk(self):
        with zipfile.ZipFile(self.inbox / "bomb.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("zeros", bytes(50_000_000))
        real = shutil.disk_usage
        with mock.patch("omegacen.pipeline.shutil.disk_usage", lambda p: real(p)._replace(free=40_000_000)):
            self.assertEqual(self.run_it()["rejected"], 1)
        self.assertIn("more than the", self.ledger()[0]["reason"])

    def test_script_without_main_guard(self):
        make_capsule(self.inbox / "a", 1)
        script = self.tmp / "plain.py"
        script.write_text(f"from omegacen.pipeline import run_pipeline\nprint(run_pipeline({str(self.config)!r}, lambda _: None)['collapsed'])\n")
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout), (0, "1\n"), r.stderr)

    def test_two_runs_at_once(self):
        for i in range(6):
            make_capsule(self.inbox / f"c{i}", i, i)
        runs = [subprocess.Popen([sys.executable, "-m", "omegacen.cli", "run", "--config", str(self.config)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(3)]
        self.assertIn(0, [r.wait() for r in runs])
        with oc.Master(self.tmp / "packs/master") as m:
            self.assertEqual(len(m), 6)
        self.assertEqual(audit(self.config, lambda _: None), 0)

    def test_extract_refuses_to_leave_its_folder(self):
        self.assertEqual(main(["extract", str(self.tmp), "../evil", str(self.tmp / "out")]), 2)


class RoundTrip(Base):
    def test_random_cells(self):
        """Random shapes, types, missing voxels, masks, steps and text, many to a file."""
        rng = np.random.default_rng(7)
        for trial in range(15):
            kinds = {n: (rng.choice(["u1", "u2", "i4", "f4", "f8"]), rng.choice([0, 0.25, 3])) for n in "abc"[:rng.integers(1, 4)]}
            cells = []
            for i in range(rng.integers(1, 6)):
                shape = tuple(int(n) for n in rng.integers(1, 14, 3))
                support = rng.random(shape) < rng.choice([0.2, 1.0])
                support.flat[0] = True
                images = {n: (rng.random(shape) * 200).astype(t) for n, (t, _) in kinds.items() if n == "a" or rng.random() < 0.8}
                steps = {n: float(kinds[n][1]) for n in images if kinds[n][1]}
                keys = {n: oc.dither.key_for(str(trial), str(i), n) for n in steps}
                cells.append(oc.Cell(f"célula {i}", images, support, {"cell": rng.random(shape) < 0.5}, steps, keys, (1.0, 0.5, 0.5),
                                     tuple(int(n) for n in rng.integers(0, 9999, 3)), {f"f{k}": float(rng.normal()) for k in rng.integers(0, 9, 3)},
                                     {"é.txt": rng.bytes(rng.integers(0, 50)), "empty": b""}, "s"))
            path = self.tmp / f"{trial}.h5"
            oc.write_part(path, cells)
            with oc.Part(path) as p:
                for c in rng.permutation(np.array(cells, object)):
                    self.assertEqual(oc.verify_cell(c, p.read(c.id)), [])
                    self.assertEqual(p.read(c.id).steps, c.steps)


class CompactCopy(Base):
    def test_rounded_raw_channel(self):
        one = np.ones((2, 5, 5), bool)
        c = oc.Cell("c", {"a": np.full(one.shape, 5.0), "raw_a": np.full(one.shape, 7.0)}, one, steps={"a": 1.0, "raw_a": 1.0},
                    keys={"a": (1, 2), "raw_a": (3, 4)})
        oc.write_part(self.tmp / "c.h5", [oc.compact(c)], profile="compact")
        with oc.Part(self.tmp / "c.h5") as p:
            self.assertEqual(p.read("c").steps, {"a": 1.0})

    def test_whatever_the_master_accepts_the_compact_copy_accepts(self):
        """Rounding can carry a value over a power of two, where float32 becomes coarser."""
        one = np.ones((1, 4, 4), bool)
        for key in (None, (1, 2), (3, 4), (5, 6)):
            for n, top in enumerate((2**24 - 1, 2**24 - 2, 2**24, 2**24 + 2, 2**23 - 1, 2**25 - 2)):
                c = oc.Cell("c", {"a": np.full(one.shape, top, "f8")}, one, steps={"a": 4.0}, keys={"a": key} if key else {})
                m = self.tmp / f"{key}{n}.h5"
                try:
                    oc.write_part(m, [c])
                except ValueError as e:
                    self.assertIn("finer than float32", str(e))
                    continue
                with oc.Part(m) as p:
                    back = p.read("c")
                self.assertEqual(oc.verify_cell(c, back), [])
                oc.write_part(self.tmp / f"{key}{n}c.h5", [oc.compact(back)], profile="compact")


class Limits(Base):
    def test_values_beyond_float32(self):
        one = np.ones((1, 2, 2), bool)
        with self.assertRaises(ValueError):
            oc.write_part(self.tmp / "x.h5", [oc.Cell("c", {"a": np.full(one.shape, 1e40)}, one, steps={"a": 1e33})])

    def test_only_the_last_line_of_the_lineage_can_be_incomplete(self):
        f = self.tmp / "l.jsonl"
        f.write_bytes(b'{"a": 1}\n{"b"\r{"c": 3}\n{"d": 4}\n')
        with self.assertRaisesRegex(ValueError, "line 2 is damaged"):
            read_ledger(f)
        f.write_bytes(b'{"a": 1}\r\n{"b": 2}\n{"c"\r')
        self.assertEqual(read_ledger(f), ([{"a": 1}, {"b": 2}], 19, 24))


class Scale(Base):
    def test_more_files_than_may_be_open(self):
        c = oc.read_capsule(make_capsule(self.tmp / "c"))
        with mock.patch.object(oc.Part, "MAX_OPEN", 3):
            for i in range(12):
                oc.write_part(self.tmp / f"m/{i:02d}.h5", [replace(c, id=f"k{i}", features={"a": float(i)})])
            with oc.Master(self.tmp / "m") as m:
                self.assertLessEqual(sum(p._h is not None for p in m.parts), 3)
                self.assertEqual([m[f"k{i}"].features["a"] for i in range(12)], list(range(12)))
                self.assertEqual(m.features()[2].ravel().tolist(), list(range(12)))
            with self.assertRaisesRegex(ValueError, "closed"):
                m["k0"]


class Certificate(unittest.TestCase):
    def test_bad_arguments(self):
        one = np.ones((2, 9, 9), bool)
        c = oc.Cell("c", {"a": np.full(one.shape, 50, "f4"), "d": np.full(one.shape, 70, "f4")}, one, {"cell": one})
        s = ct.redither(c, {"a": 1, "d": 1})
        for bad in (-1, 1, 2, float("nan")):
            for f in (lambda: ct.mean(s, "a", delta=bad), lambda: ct.correlation(s, "a", "d", delta=bad), lambda: ct.redither(c, {"a": bad if bad < 1 else 0})):
                with self.assertRaises(ValueError):
                    f()
        for f in (lambda: ct.mean(s, "zz"), lambda: ct.plan_steps([], {"a": 0.1}), lambda: ct.compare([ct.Interval(float("nan"), 0, 1)], [ct.Interval(0, 0, 0)]),
                  lambda: ct.mean(replace(c, images={"a": np.full(one.shape, np.nan)}), "a")):
            with self.assertRaises(ValueError):
                f()

    def test_step_finer_than_float32(self):
        one = np.ones((2, 9, 9), bool)
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(ValueError, "finer than float32"):
            oc.write_part(Path(t) / "x.h5", [oc.Cell("c", {"a": np.full(one.shape, 60000, "f4")}, one, steps={"a": 2.0**-12})])


if __name__ == "__main__":
    unittest.main()
