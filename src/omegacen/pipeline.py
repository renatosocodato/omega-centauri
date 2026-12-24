"""Turn whatever arrives in the incoming folder into verified master files, and keep the lineage."""
import csv
import hashlib
import json
import os
import shutil
import tempfile
import tomllib
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np

from .capsule import STEPS, is_capsule, read_capsule
from .model import SETTINGS, compact
from .store import Master, Part, verify_cell, write_part
from .table import read_table

DEFAULTS = {"incoming": "incoming", "master": "packs/master", "compact": "packs/compact", "ledger": "registry/lineage.jsonl",
            "catalog": "registry/master_catalog.csv", "annotations": ""}


def load_config(path):
    path = Path(path).resolve()
    c = tomllib.loads(path.read_text())
    unknown = set(c) - {"paths", "run", "table", "steps"} | set(c.get("paths", {})) - set(DEFAULTS) | set(c.get("steps", {})) - set(STEPS)
    unknown |= set(c.get("run", {})) - {"cells_per_file", "workers", "exact", "margin", "dither"}
    if unknown:
        raise ValueError(f"{path.name}: unknown settings {sorted(unknown)}")
    paths = {k: (path.parent / v if v else None) for k, v in {**DEFAULTS, **c.get("paths", {})}.items()}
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
        for name, image in c.images.items():
            v = image[c.support]
            if v.dtype.kind == "f" and not np.isfinite(v).all():
                raise ValueError(f"{c.id}: non-finite value in {name}")
            if (s := c.steps.get(name)) and np.abs(v).max(initial=0) / s >= 2**31 - 1:
                raise ValueError(f"{c.id}: {name} is too large for step {s}")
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
    with open(folder / ".lock", "w") as h:
        try:
            import fcntl
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # Windows: no lock
            pass
        except OSError:
            raise RuntimeError("another omegacen run is using this master folder") from None
        yield


def run_pipeline(config, log=print):
    """Process everything new. Returns {"collapsed", "rejected", "skipped"} counts."""
    from . import __version__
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
        with paths["ledger"].open("a") as h:
            for e in entries:
                h.write(json.dumps({"time": now(), "software": "omegacen " + __version__, **e}, ensure_ascii=False) + "\n")
            h.flush()
            os.fsync(h.fileno())

    with _lock(paths["master"]):
        ledger = [json.loads(x) for x in paths["ledger"].read_text().splitlines()] if paths["ledger"].exists() else []
        # The master files are the truth; the ledger is their history. Repair what an interrupted run left out.
        with Master(paths["master"]) as m:
            known = {c: (p.cells["source_sha256"][i].decode(), p.path.name) for p in m.parts for i, c in enumerate(p.ids)}
            logged = {(e.get("cell"), e.get("file")) for e in ledger}
            lost = [dict(event="recovered", cell=c, source_sha256=s, file=f, file_sha256=sha256(paths["master"] / f))
                    for c, (s, f) in known.items() if (c, f) not in logged]
            if lost:
                record(lost)
            for p in m.parts:
                if paths["compact"] and not (paths["compact"] / p.path.name).exists():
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
            with ProcessPoolExecutor(run["workers"]) as pool:
                active = {}
                while queue or active:
                    while queue and len(active) < run["workers"]:
                        batch, exclude = queue.pop()
                        active[pool.submit(_build, batch, staging, run, table, exclude, bool(paths["compact"]))] = batch, exclude
                    for f in wait(active, return_when=FIRST_COMPLETED).done:
                        batch, exclude = active.pop(f)
                        files, rejected, repeated = f.result()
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
        with paths["annotations"].open(newline="") as h:
            reader = csv.DictReader(h)
            fields = [f for f in reader.fieldnames if f != "capsule_id"]
            notes = {r["capsule_id"]: r for r in reader}
    tmp, missing = paths["catalog"].with_suffix(".tmp"), 0
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with Master(paths["master"]) as m, tmp.open("w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["capsule_id", "file", "n_z", "n_y", "n_x", "source_sha256", *fields])
        for p in m.parts:
            for i, c in enumerate(p.ids):
                missing += bool(paths["annotations"]) and c not in notes
                w.writerow([c, p.path.name, *p.cells["shape_zyx"][i], p.cells["source_sha256"][i].decode(), *(notes.get(c, {}).get(f, "") for f in fields)])
    os.replace(tmp, paths["catalog"])
    if missing:
        log(f"{missing} cells have no row in {paths['annotations'].name}")


def audit(config, log=print):
    """Check every master file against the hash in the ledger. Returns the number of problems."""
    paths, _, _ = load_config(config)
    expected = {}
    for x in paths["ledger"].read_text().splitlines() if paths["ledger"].exists() else []:
        e = json.loads(x)
        if "file" in e:
            expected[e["file"]] = e["file_sha256"]
    present = {p.name for p in paths["master"].glob("*.h5")}
    bad = [f"{f}: missing" for f in sorted(set(expected) - present)] + [f"{f}: not in the ledger" for f in sorted(present - set(expected))]
    bad += [f"{f}: content changed" for f in sorted(present & set(expected)) if sha256(paths["master"] / f) != expected[f]]
    for b in bad:
        log("PROBLEM " + b)
    log(f"{len(present)} files checked, {len(bad)} problems")
    return len(bad)
