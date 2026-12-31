"""Archive committed PARL batches on persistent storage, without copying serving caches."""
import fcntl
import hashlib
import os
import re
import json
from pathlib import Path
import shutil
import sqlite3
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
NAME = os.environ["MG_RUN_NAME"]
if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", NAME):
    raise ValueError("Invalid run name")
RUN = ROOT / "parl/run" / NAME
DEST = Path(os.environ["MG_BACKUP_ROOT"]).resolve() / NAME
if DEST == RUN.resolve() or DEST.is_relative_to(RUN.resolve()):
    raise ValueError("Select a separate backup location")
INTERVAL = 20


def retain(uid, version):
    """Copy one verified restart point, retire only this job's prior rolling copy."""
    idx = int(uid[1:])
    assert uid == f"b{idx:05d}" and version == "policy-" + uid
    checkpoint = RUN / "checkpoints" / version
    target = DEST / ("epochs" if idx % INTERVAL == 0 else "recovery") / version
    target.mkdir(parents=True, exist_ok=True)
    checks = {}
    for rel in ("adapter/adapter_model.safetensors", "adapter/adapter_config.json",
                "optimizer.pt", "batch.json"):
        src = checkpoint / rel
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        with src.open("rb") as f, dst.open("rb") as g:
            checks[rel] = hashlib.file_digest(f, "sha256").hexdigest()
            if checks[rel] != hashlib.file_digest(g, "sha256").hexdigest():
                raise OSError(f"Checkpoint verification failed: {rel}")
    (target / "verified.json").write_text(json.dumps(checks))
    if os.getenv("MG_PRUNE_ROLLING") != "1" or idx <= 1 or (idx-1) % INTERVAL == 0:
        return
    old = f"policy-b{idx-1:05d}"
    local = RUN / "checkpoints" / old
    previous = DEST / "recovery" / old
    if not (previous / "verified.json").is_file() or local.is_symlink() or previous.is_symlink():
        return
    if json.loads((local / "batch.json").read_text())["spec"]["policy_version"] != old:
        raise ValueError("Unexpected previous checkpoint")
    # The per-batch report stays available to the controller and SwanLab.
    if (local / "adapter").is_dir() and not (local / "adapter").is_symlink():
        shutil.rmtree(local / "adapter")
    (local / "optimizer.pt").unlink(missing_ok=True)
    shutil.rmtree(previous)


def archive(uid, version):
    assert version == "policy-" + uid
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        local = Path(tmp) / (uid + ".tar.gz")
        part = Path(tmp) / (uid + ".sqlite3")
        with sqlite3.connect(part) as db:
            db.execute("ATTACH DATABASE ? AS src", (str(RUN / "queue.sqlite3"),))
            for table in ("config", "batches", "task_descriptions", "mobilegym_split",
                          "decisions", "groups_data", "judgments", "judgment_parts"):
                stmt = db.execute("SELECT sql FROM src.sqlite_master WHERE type='table' AND name=?",
                                  (table,)).fetchone()[0]
                db.execute(stmt)
                sql = f"INSERT INTO main.{table} SELECT * FROM src.{table}"
                if table in ("decisions","groups_data","judgments","judgment_parts"):
                    db.execute(sql + " WHERE batch_id=?", (uid,))
                else:
                    db.execute(sql)
            db.execute("UPDATE main.batches SET policy=NULL,published=NULL WHERE batch_id>?", (uid,))
            db.execute("CREATE INDEX decisions_by_task ON decisions(batch_id,task)")
            paths = {s for row in db.execute("SELECT replay FROM main.decisions")
                     for s in json.loads(row[0])["images"]}
            assert db.execute("SELECT count(*) FROM main.judgments").fetchone()[0] == 8
        db.close()
        with tarfile.open(local, "w:gz", compresslevel=1) as tar:
            tar.add(part, arcname="db/" + part.name)
            for path in paths:
                assert Path(path).name == path
                tar.add(RUN/"media"/path, arcname="media/"+path)
            sampling = f"sampling/verified/{uid}" if (RUN/"sampling/verified"/uid).is_dir() else f"sampling/{uid}"
            for rel in [sampling, f"logs/sample-{uid}.log", f"logs/train-{uid}.log",
                        f"checkpoints/{version}/batch.json"]:
                tar.add(RUN/rel, arcname=rel)
            for rel in ("shuffle.json", "credit-transition.json"):
                if (RUN / rel).is_file():
                    tar.add(RUN / rel, arcname=rel)
        with local.open("rb") as stream:
            digest = hashlib.file_digest(stream,"sha256").hexdigest()
        shutil.copyfile(local, DEST/local.name)
        with (DEST/local.name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise OSError("incomplete archive")
        retain(uid, version)
        (DEST/(uid+".sha256")).write_text(f"{digest}  {local.name}\n")
        print(time.ctime(), uid, local.stat().st_size, len(paths), flush=True)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    RUN.mkdir(exist_ok=True, parents=True)
    lock = (RUN / "backup.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    done = {p.stem for p in DEST.glob("b*.sha256")}
    while True:
        try:
            with sqlite3.connect(f"file:{RUN}/queue.sqlite3?mode=ro",uri=True) as db:
                rows = db.execute("SELECT batch_id,published FROM batches WHERE published IS NOT NULL ORDER BY idx").fetchall()
            for uid, version in rows:
                if uid not in done:
                    archive(uid,version)
                    done.add(uid)
            if len(rows) == 240:
                break
        except Exception as exc:
            print(time.ctime(), repr(exc), getattr(exc, "filename", None), flush=True)
        time.sleep(30)
