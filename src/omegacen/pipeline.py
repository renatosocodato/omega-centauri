"""Turn whatever arrives in the incoming folder into verified master files, and keep the lineage."""
import csv
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import tomllib
import zipfile
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np

from .capsule import STEPS, is_capsule, read_capsule
from .model import SETTINGS, check_cell, compact
from .store import FORMAT_VERSION, Master, Part, verify_cell, write_part
from .table import read_table

DEFAULTS = {"incoming": "incoming", "master": "packs/master", "compact": "packs/compact", "ledger": "registry/lineage.jsonl",
            "catalog": "registry/master_catalog.csv", "annotations": ""}


def load_config(path):
    path = Path(path).resolve()
    c = tomllib.loads(path.read_text(encoding="utf-8"))
    unknown = set(c) - {"paths", "run", "table", "steps"} | set(c.get("paths", {})) - set(DEFAULTS) | set(c.get("steps", {})) - set(STEPS)
    unknown |= set(c.get("run", {})) - {"cells_per_file", "workers", "exact", "margin", "dither"}
    if unknown:
        raise ValueError(f"{path.name}: unknown settings {sorted(unknown)}")
    paths = {k: (path.parent / v if v else None) for k, v in {**DEFAULTS, **c.get("paths", {})}.items()}
    if paths["compact"]:
        a, b = (paths[k].resolve() for k in ("master", "compact"))
        if a == b or a in b.parents or b in a.parents:
            raise ValueError("the master and compact folders must be separate")
    run = {"cells_per_file": 2000, "workers": 1, "exact": False, "margin": 3, "dither": True, **c.get("run", {}), "steps": c.get("steps", {})}
    if any(not s > 0 for s in run["steps"].values()):
        raise ValueError("steps must be positive")
    if run["cells_per_file"] < 1 or run["workers"] < 1:
        raise ValueError("cells_per_file and workers must be at least 1")
    return paths, run, c.get("table")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    with open(path, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def discover(incoming, tables):
    """Every zip, capsule folder and (when [table] is set) CSV file. A capsule folder is one input."""
    found = []
    for root, dirs, files in os.walk(incoming):
        root = Path(root)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__MACOSX")
        if is_capsule(root):
            found.append(root)
            dirs[:] = []
            continue
        for f in sorted(files):
            if not f.startswith(".") and (f.lower().endswith(".zip") or (tables and f.lower().endswith(".csv"))):
                found.append(root / f)
    return found


def fingerprint(path):
    """Cheap identity used to skip inputs already processed; content hashes are what the lineage relies on."""
    files = [path] if path.is_file() else [f for f in sorted(path.rglob("*")) if f.is_file()]
    stats = [f.stat() for f in files]
    return [len(files), sum(s.st_size for s in stats), max(s.st_mtime_ns for s in stats)]


@contextmanager
def _opened(path):
    """Yield the capsule folders of an input, unpacking a zip into a temporary folder."""
    if path.is_dir():
        yield [path]
        return
    with tempfile.TemporaryDirectory(prefix="omegacen-") as tmp, zipfile.ZipFile(path) as z:
        for i in z.infolist():
            p = PurePosixPath(i.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in i.filename or ":" in i.filename or (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"unsafe path in zip: {i.filename}")
        size, free = sum(i.file_size for i in z.infolist()), shutil.disk_usage(tmp).free
        if size > 0.9 * free:
            raise ValueError(f"unpacks to {size / 1e9:.1f} GB, more than the {free / 1e9:.1f} GB free in the temporary folder")
        z.extractall(tmp)
        found = [f.parent.parent for f in sorted(Path(tmp).rglob(SETTINGS)) if "__MACOSX" not in f.parts]
        if not found:
            raise ValueError(f"no capsule in the zip (no {SETTINGS})")
        yield found


def load(path, run, table):
    """All cells of one input. Any problem rejects the whole input."""
    if path.suffix.lower() == ".csv" and path.is_file():
        cells = list(read_table(path, **(table or {})))
    else:
        with _opened(path) as folders:
            cells = [read_capsule(f, run["exact"], run["steps"], run["dither"]) for f in folders]
    for c in cells:
        check_cell(c)
    ids = [c.id for c in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("the same cell appears twice in this input")
    return cells


def _signature(cell):
    return tuple((k, "step" if cell.steps.get(k) else v.dtype.str, cell.steps.get(k, 0), k in cell.keys) for k, v in sorted(cell.images.items()))


def _build(inputs, staging, run, table, exclude, want_compact):
    """Worker: write and verify one or more staged files from a batch of inputs."""
    files, rejected, repeated = [], [], []
    pending = list(inputs)
    taken = dict(exclude)
    while pending:
        used, deferred, signature, records = [], [], None, []

        def cells():
            nonlocal signature
            for path in pending:
                try:
                    batch = load(path, run, table)
                    clash = [c.id for c in batch if taken.get(c.id, c.source_sha256) != c.source_sha256]
                    if clash:
                        raise ValueError(f"a different version of this cell is already in the master: {', '.join(clash[:3])}")
                except Exception as e:
                    rejected.append((path, f"{type(e).__name__}: {e}"))
                    continue
                if all(c.id in taken for c in batch):
                    repeated.append(path)
                    continue
                kinds = {_signature(c) for c in batch}
                if len(kinds) > 1:
                    rejected.append((path, "ValueError: cells of one input have different channels"))
                    continue
                signature = signature or next(iter(kinds))
                if kinds != {signature}:
                    deferred.append(path)
                    continue
                used.append(path)
                for c in batch:
                    if c.id not in taken:
                        taken[c.id] = c.source_sha256
                        records.append(dict(cell=c.id, source_sha256=c.source_sha256, input=path, omitted=c.omitted))
                        yield c

        fd, name = tempfile.mkstemp(dir=staging, suffix=".h5")
        os.close(fd)
        os.unlink(name)
        try:
            write_part(name, cells())
        except ValueError as e:
            if str(e) != "no cells":
                raise
            pending = deferred  # everything else in this round was rejected or repeated
            continue
        small = None
        with Part(name) as part:
            wanted = {r["cell"] for r in records}
            for path in used:  # read every source again and compare it with what is on disk
                for c in load(path, run, table):
                    if c.id in wanted and (bad := verify_cell(c, part.read(c.id))):
                        raise RuntimeError(f"{c.id}: stored copy differs from the source: {', '.join(bad)}")
            if want_compact:
                small = name + ".compact"
                write_part(small, (compact(part.read(i), run["margin"]) for i in part.ids), profile="compact")
        files.append((name, small, records))
        pending = deferred
    return files, rejected, repeated


@contextmanager
def _lock(folder):
    """One run at a time per master folder."""
    with open(folder / ".lock", "wb") as h:
        try:
            import fcntl
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # Windows: no lock
            pass
        except OSError:
            raise RuntimeError("another omegacen run is using this master folder") from None
        yield


class _Here(Executor):
    """One worker needs no other process, so scripts and notebooks work without a main guard."""

    def submit(self, f, *args):
        future = Future()
        try:
            future.set_result(f(*args))
        except Exception as e:
            future.set_exception(e)
        return future


def read_ledger(path):
    """Entries, plus the length of the readable part. Only the last line can be cut, by a crash or a full disk."""
    entries, good = [], 0
    data = path.read_bytes() if path.exists() else b""
    for n, line in enumerate(io.BytesIO(data), 1):
        if not line.endswith(b"\n"):
            break  # only a line without its end can be a half-written one
        try:
            entries.append(json.loads(line))
        except ValueError:
            raise ValueError(f"{path.name}: line {n} is damaged; restore the file from a backup") from None
        good += len(line)
    return entries, good, len(data)


def check_space(folder, batch, prints):
    """Stop early: HDF5 can end the whole program when a disk fills up during a write."""
    need = sum(prints[p][1] if p.suffix.lower() == ".zip" else prints[p][1] / 8 for p in batch)
    free = shutil.disk_usage(folder).free
    if need > free:
        raise OSError(f"not enough disk space in {folder}: {free / 1e6:.0f} MB free, about {need / 1e6:.0f} MB needed; use a smaller cells_per_file or free some space")


def compact_ok(path, ids):
    try:
        with Part(path) as p:
            return p.profile == "compact" and p.ids == ids
    except (OSError, ValueError):
        return False


def _record(ledger, entries):
    from . import __version__
    with ledger.open("a", encoding="utf-8") as h:
        for e in entries:
            h.write(json.dumps({"time": now(), "software": "omegacen " + __version__, **e}, ensure_ascii=False) + "\n")
        h.flush()
        os.fsync(h.fileno())


def run_pipeline(config, log=print):
    """Process everything new. Returns {"collapsed", "rejected", "skipped"} counts."""
    paths, run, table = load_config(config)
    base = Path(config).resolve().parent
    if not paths["incoming"].is_dir():
        raise FileNotFoundError(f"incoming folder not found: {paths['incoming']}")
    for k in ("master", "compact"):
        if paths[k]:
            paths[k].mkdir(parents=True, exist_ok=True)
    paths["ledger"].parent.mkdir(parents=True, exist_ok=True)

    def rel(p):
        return os.path.relpath(p, base)

    def record(entries):
        _record(paths["ledger"], entries)

    with _lock(paths["master"]):
        ledger, good, size = read_ledger(paths["ledger"])
        if good < size:
            os.truncate(paths["ledger"], good)
            log(f"removed an incomplete last line from {paths['ledger'].name}")
        # The master files are the truth; the ledger is their history. Repair what an interrupted run left out.
        with Master(paths["master"]) as m:
            known = {c: (p.cells["source_sha256"][i].decode(), p.path.name) for p in m.parts for i, c in enumerate(p.ids)}
            logged = set()
            for e in ledger:  # a file retired by `upgrade` and still here was interrupted mid-way: record it again
                if e.get("event") == "retired":
                    logged = {x for x in logged if x[1] != e["file"]}
                else:
                    logged.add((e.get("cell"), e.get("file")))
            lost = [dict(event="recovered", cell=c, source_sha256=s, file=f, file_sha256=sha256(paths["master"] / f))
                    for c, (s, f) in known.items() if (c, f) not in logged]
            if lost:
                record(lost)
            for p in m.parts:
                if paths["compact"] and not compact_ok(paths["compact"] / p.path.name, p.ids):
                    (paths["compact"] / p.path.name).unlink(missing_ok=True)
                    write_part(paths["compact"] / p.path.name, (compact(p.read(i), run["margin"]) for i in p.ids), profile="compact")
        done = {(e["input"], tuple(e["fingerprint"])) for e in ledger if e["event"] in ("collapsed", "repeated")
                and (e["event"] == "repeated" or e["cell"] in known)}
        prints, todo = {}, []
        found = discover(paths["incoming"], table is not None)
        for p in found:
            prints[p] = fingerprint(p)
            if (rel(p), tuple(prints[p])) not in done:
                todo.append(p)
        counts = {"collapsed": 0, "rejected": 0, "skipped": len(found) - len(todo)}
        n = run["cells_per_file"]
        queue = [(todo[i:i + n], {}) for i in range(0, len(todo), n)]
        for old in paths["master"].glob(".staging-*"):  # left by a killed run; the lock is ours, so nobody uses them
            shutil.rmtree(old)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=paths["master"]))
        try:
            with (ProcessPoolExecutor(run["workers"]) if run["workers"] > 1 else _Here()) as pool:
                active = {}
                while queue or active:
                    while queue and len(active) < run["workers"]:
                        batch, exclude = queue.pop()
                        check_space(paths["master"], batch, prints)
                        active[pool.submit(_build, batch, staging, run, table, exclude, bool(paths["compact"]))] = batch, exclude
                    for f in wait(active, return_when=FIRST_COMPLETED).done:
                        batch, exclude = active.pop(f)
                        try:
                            files, rejected, repeated = f.result()
                        except BrokenProcessPool:
                            raise RuntimeError("a worker process was stopped, perhaps for lack of memory; try fewer workers") from None
                        except (OSError, MemoryError):
                            raise  # the computer's problem, not an input's
                        except Exception as e:
                            if len(batch) > 1:  # find the input responsible, so that it cannot hold up the others
                                half = len(batch) // 2
                                queue += [(batch[:half], exclude), (batch[half:], exclude)]
                                continue
                            files, rejected, repeated = [], [(batch[0], f"{type(e).__name__}: {e}")], []
                        clash = {r["cell"]: known[r["cell"]][0] for _, _, rs in files for r in rs if r["cell"] in known}
                        if clash:  # some of these cells are already stored: redo the batch without them
                            queue.append((batch, {**exclude, **clash}))
                            for name, small, _ in files:
                                for x in filter(None, (name, small)):
                                    os.unlink(x)
                            continue
                        for name, small, records in files:
                            digest = sha256(name)
                            final = f"part-{digest[:12]}.h5"
                            os.replace(name, paths["master"] / final)
                            if small:
                                os.replace(small, paths["compact"] / final)
                            record(dict(event="collapsed", cell=r["cell"], input=rel(r["input"]), fingerprint=prints[r["input"]],
                                        source_sha256=r["source_sha256"], file=final, file_sha256=digest, not_stored=r["omitted"]) for r in records)
                            known.update({r["cell"]: (r["source_sha256"], final) for r in records})
                            counts["collapsed"] += len(records)
                            log(f"{final}: {len(records)} cells, {(paths['master'] / final).stat().st_size / 1e6:.1f} MB, verified")
                        record(dict(event="rejected", input=rel(p), fingerprint=prints[p], reason=why) for p, why in rejected)
                        record(dict(event="repeated", input=rel(p), fingerprint=prints[p]) for p in repeated)
                        counts["rejected"] += len(rejected)
                        counts["skipped"] += len(repeated)
                        for p, why in rejected:
                            log(f"REJECTED {rel(p)}: {why}")
        finally:
            shutil.rmtree(staging)
        write_catalog(paths, log)
    log(f"{counts['collapsed']} cells collapsed, {counts['rejected']} inputs rejected, {counts['skipped']} already done")
    return counts


def write_catalog(paths, log=print):
    """One row per cell in the master, joined with the annotation table on `capsule_id`."""
    notes, fields = {}, []
    if paths["annotations"] and paths["annotations"].exists():
        with paths["annotations"].open(newline="", encoding="utf-8-sig") as h:
            reader = csv.DictReader(h)
            fields = [f for f in reader.fieldnames if f != "capsule_id"]
            notes = {r["capsule_id"]: r for r in reader}
    tmp, missing = paths["catalog"].with_suffix(".tmp"), 0
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with Master(paths["master"]) as m, tmp.open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["capsule_id", "file", "n_z", "n_y", "n_x", "source_sha256", *fields])
        for p in m.parts:
            for i, c in enumerate(p.ids):
                missing += bool(paths["annotations"]) and c not in notes
                w.writerow([c, p.path.name, *p.cells["shape_zyx"][i], p.cells["source_sha256"][i].decode(), *(notes.get(c, {}).get(f, "") for f in fields)])
    os.replace(tmp, paths["catalog"])
    if missing:
        log(f"{missing} cells have no row in {paths['annotations'].name}")


CHECKSUMS_SINCE = (0, 3, 0)  # files written earlier have no checksum on their structure


def outdated(part):
    """True for a file of an earlier format version, or one written before structure checksums existed."""
    software = part.h.attrs.get("software", b"")
    software = software.decode() if isinstance(software, bytes) else str(software)
    version = tuple(int(x) for x in re.findall(r"\d+", software)[:3])
    return int(part.h.attrs["format_version"]) < FORMAT_VERSION or version < CHECKSUMS_SINCE


def upgrade(config, log=print):
    """Write master files of an earlier format again, from their sources. Returns {"upgraded", "kept"} file counts.

    A file is replaced only if every one of its cells is found again in an unchanged source. The old file is moved
    to `retired/` inside the master folder, never deleted, and the lineage records which file replaced which.
    """
    paths, run, table = load_config(config)
    base = Path(config).resolve().parent
    counts = {"upgraded": 0, "kept": 0}
    with _lock(paths["master"]):
        ledger, good, size = read_ledger(paths["ledger"])
        if good < size:
            raise ValueError(f"{paths['ledger'].name} has an incomplete last line; `omegacen run` repairs it")
        with Master(paths["master"]) as m:
            where = {c: (p.path.name, p.cells["source_sha256"][i].decode()) for p in m.parts for i, c in enumerate(p.ids)}
            old = [p.path.name for p in m.parts if outdated(p)]
        for stale in paths["master"].glob(".staging-*"):
            shutil.rmtree(stale)
        for name in old:
            cells = {c: s for c, (f, s) in where.items() if f == name}
            inputs = {e["cell"]: base / e["input"] for e in ledger if e.get("file") == name and e.get("cell") in cells and e.get("input")}
            missing = [c for c in cells if c not in inputs or not inputs[c].exists()]
            if missing:
                counts["kept"] += 1
                log(f"KEPT {name}: the source of {missing[0]}" + (f" and {len(missing) - 1} more" if len(missing) > 1 else "") + " is no longer there")
                continue
            staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=paths["master"]))
            try:
                sources = sorted(set(inputs.values()))
                others = {c: s for c, (f, s) in where.items() if f != name}
                files, rejected, _ = _build(sources, staging, run, table, others, bool(paths["compact"]))
                got = {r["cell"]: r["source_sha256"] for _, _, records in files for r in records}
                why = _differs(paths["master"] / name, files) if got == cells and not rejected else "its source has changed"
                if why:
                    counts["kept"] += 1
                    log(f"KEPT {name}: {why}")
                    continue
                # The old file leaves the lineage first: a crash from here on costs nothing that `run` does not redo.
                _record(paths["ledger"], [dict(event="retired", file=name, file_sha256=sha256(paths["master"] / name))])
                (paths["master"] / "retired").mkdir(exist_ok=True)
                os.replace(paths["master"] / name, paths["master"] / "retired" / name)
                if paths["compact"]:
                    (paths["compact"] / name).unlink(missing_ok=True)
                for staged, small, records in files:
                    digest = sha256(staged)
                    final = f"part-{digest[:12]}.h5"
                    os.replace(staged, paths["master"] / final)
                    if small:
                        os.replace(small, paths["compact"] / final)
                    _record(paths["ledger"], (dict(event="upgraded", cell=r["cell"], input=os.path.relpath(r["input"], base),
                                                   fingerprint=fingerprint(r["input"]), source_sha256=r["source_sha256"], file=final,
                                                   file_sha256=digest, replaces=name, not_stored=r["omitted"]) for r in records))
                    where.update({r["cell"]: (final, r["source_sha256"]) for r in records})
                    log(f"{name} -> {final}: {len(records)} cells, verified against the source")
                counts["upgraded"] += 1
            finally:
                shutil.rmtree(staging)
        write_catalog(paths, log)
    log(f"{counts['upgraded']} files upgraded, {counts['kept']} kept as they were")
    return counts


def _differs(old, files):
    """Compare what was stored exactly (raw counts, masks) in the old file and the new ones. Returns the first difference."""
    with Part(old) as a:
        for staged, _, records in files:
            with Part(staged) as b:
                for r in records:
                    x, y = (p.read(r["cell"], documents=False) for p in (a, b))
                    if x.shape != y.shape or not np.array_equal(x.support, y.support):
                        return f"{r['cell']} has another shape in the source"
                    for k in set(x.masks) & set(y.masks):
                        if not np.array_equal(x.masks[k], y.masks[k]):
                            return f"mask {k} of {r['cell']} differs from the source"
                    for k in set(x.images) & set(y.images):
                        if not x.steps.get(k) and not y.steps.get(k) and not np.array_equal(x.images[k], y.images[k], equal_nan=True):
                            return f"{k} of {r['cell']} differs from the source"
    return None


def audit(config, log=print):
    """Check every master file against the hash in the ledger. Returns the number of problems."""
    paths, _, _ = load_config(config)
    expected = {}
    entries, good, size = read_ledger(paths["ledger"])
    for e in entries:
        if e.get("event") == "retired":  # replaced by `upgrade`; the old file was moved out of the master
            expected.pop(e["file"], None)
        elif "file" in e:
            expected[e["file"]] = e["file_sha256"]
    present = {p.name for p in paths["master"].glob("*.h5")}
    bad = [f"{f}: missing" for f in sorted(set(expected) - present)] + [f"{f}: not in the ledger" for f in sorted(present - set(expected))]
    bad += [f"{f}: content changed" for f in sorted(present & set(expected)) if sha256(paths["master"] / f) != expected[f]]
    if good < size:
        bad.append(f"{paths['ledger'].name}: the last line is incomplete; the next run repairs it")
    if paths["compact"]:
        for f in sorted(present):
            try:
                with Part(paths["master"] / f) as p:
                    ids = p.ids
            except ValueError:
                continue  # already reported above
            if not compact_ok(paths["compact"] / f, ids):
                bad.append(f"{f}: the compact copy is missing or damaged; the next run rebuilds it")
                continue
            try:
                with Part(paths["compact"] / f) as p:
                    p.check()
            except ValueError:
                bad.append(f"{f}: the compact copy has damaged values; delete it and the next run rebuilds it")
    for b in bad:
        log("PROBLEM " + b)
    log(f"{len(present)} files checked, {len(bad)} problems")
    return len(bad)
