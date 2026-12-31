"""Durable task assignment and idempotent external-rollout ingestion."""

import argparse
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import re
import sqlite3
from urllib.error import HTTPError, URLError

from .advantages import perturbation_config, validate_group
from .models import BACKBONES, GUI_OWL, UI_TARS
from .recording import MAX_CONTEXT, MEDIA_ROOT, forward_chat, response_roles


PROJECT = Path(__file__).resolve().parents[1]


class RolloutServer(ThreadingHTTPServer):
    # Allow simultaneous connects from 64 independent MobileGym contexts.
    request_queue_size = 256


def _recording_tables(con):
    con.execute("""CREATE TABLE IF NOT EXISTS task_descriptions (
        task_id TEXT PRIMARY KEY, description TEXT NOT NULL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS decisions (
        completion_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, policy TEXT NOT NULL,
        answer TEXT NOT NULL, replay BLOB NOT NULL, task TEXT)""")
    con.execute("""CREATE INDEX IF NOT EXISTS decisions_by_task ON decisions(batch_id, task)""")
    con.execute("""CREATE TABLE IF NOT EXISTS judgments (
        batch_id TEXT, task TEXT, payload BLOB NOT NULL, PRIMARY KEY(batch_id, task))""")
    _judgment_parts_table(con)


def _judgment_parts_table(con):
    con.execute("""CREATE TABLE IF NOT EXISTS judgment_parts (
        batch_id TEXT NOT NULL, task TEXT NOT NULL, rollout_id TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('thought', 'action', 'recovery')),
        fingerprint TEXT NOT NULL, payload BLOB NOT NULL,
        PRIMARY KEY(batch_id, task, rollout_id, role))""")


@contextmanager
def transaction(db, write=False):
    con = sqlite3.connect(db, timeout=45, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield con
        con.commit()
    finally:
        con.close()


def _mixed_plan(catalog, per_type, rng):
    """One task per lane and type. Distinct offsets keep IDs unique within a batch."""
    kinds = list(catalog)
    tasks = list(catalog[kinds[0]])
    if any(set(ids) != set(tasks) for ids in catalog.values()):
        raise ValueError("Mixed batches require the same task catalog for every perturbation")
    rounds, remainder = divmod(len(tasks), per_type)
    if remainder or rounds < len(kinds):
        raise ValueError("Mixed batches require an exact partition and enough distinct tasks for all types")
    rng.shuffle(tasks)
    batches = [{} for _ in range(rounds)]
    for start in range(0, len(tasks), rounds):
        lane = tasks[start:start + rounds]
        offsets = rng.sample(range(rounds), len(kinds))
        for i, assignment in enumerate(batches):
            for kind, offset in zip(kinds, offsets, strict=True):
                assignment[lane[(i + offset) % rounds]] = kind
    # NULL kind means the tasks column is a task -> type map. Legacy rows store a list.
    return [(None, assignment) for assignment in batches]


def _queue_model(config):
    # Queues predating model selection were exclusively UI-TARS.
    return BACKBONES[config["model_key"]] if "model_key" in config.keys() else UI_TARS


def initialize(db, catalog, seed=42, batch_size=None, group_size=8, *, perturbation_type=None, schedule="auto",
               backbone=UI_TARS, reward_mode="legacy"):
    """Accept the local AndroidWorld task list or a legacy type-to-ID catalog."""
    supplied = catalog
    descriptions = {}
    if isinstance(catalog, list):
        config = perturbation_config()
        kinds = config["perturbations_list"]
        if perturbation_type is not None:
            if perturbation_type not in kinds:
                raise ValueError(f"Unknown perturbation type: {perturbation_type}")
            kinds = [perturbation_type]
        if len(kinds) != len(set(kinds)) or not set(kinds).issubset(config["types"]):
            raise ValueError("Each scheduled perturbation must have a unique entry in pert.json")
        if len(catalog) != config["tasks_per_type"] or group_size != config["group_size"]:
            raise ValueError("Task count or group size differs from pert.json")
        for task in catalog:
            task_id, desc = task["task_id"], task["task_desc"]
            if task_id in descriptions or not isinstance(desc, str) or not desc.strip():
                raise ValueError(f"Duplicate ID or missing task description: {task_id}")
            descriptions[task_id] = desc
        catalog = {kind: list(descriptions) for kind in kinds}
    elif perturbation_type is not None:
        catalog = {perturbation_type: catalog[perturbation_type]}
    if not isinstance(catalog, dict) or not catalog or group_size <= 0 or (batch_size is not None and batch_size <= 0):
        raise ValueError("Expected {perturbation_type: [task_ids]} and positive batch/group sizes")
    if schedule not in {"auto", "mixed", "serial", "split"}:
        raise ValueError("Invalid scheduling mode")
    for kind, tasks in catalog.items():
        if not isinstance(kind, str) or not kind.strip() or not isinstance(tasks, list) or not tasks:
            raise ValueError("Empty or invalid perturbation type or task list")
        if not all(isinstance(t, str) and t.strip() for t in tasks) or len(set(tasks)) != len(tasks):
            raise ValueError(f"Expected unique non-empty string task IDs for {kind}")
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    with transaction(db, write=True) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS config (
            fingerprint TEXT NOT NULL, group_size INTEGER NOT NULL, model_key TEXT NOT NULL)""")
        con.execute("""CREATE TABLE IF NOT EXISTS batches (
            idx INTEGER PRIMARY KEY, batch_id TEXT UNIQUE, kind TEXT, tasks TEXT,
            policy TEXT, published TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS groups_data (
            batch_id TEXT, task TEXT, payload BLOB NOT NULL, PRIMARY KEY(batch_id, task))""")
        _recording_tables(con)
        old = con.execute("SELECT * FROM config").fetchone()
        if old and _queue_model(old) != backbone:
            raise ValueError(f"{db} belongs to {_queue_model(old).name}, not {backbone.name}. "
                             "Choose a separate --run-dir for each model.")
        if schedule == "auto":
            if old:
                first = con.execute("SELECT kind FROM batches ORDER BY idx LIMIT 1").fetchone()
                locked = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='mobilegym_split'").fetchone()
                schedule = "split" if locked else "mixed" if first["kind"] is None else "serial"
            else:
                schedule = "mixed" if descriptions and len(catalog) > 1 else "serial"
        if schedule == "split":
            from .fixed_plan import read_plan
            fixed = read_plan()
            if reward_mode not in ("legacy", "verified") or (reward_mode == "verified" and backbone != UI_TARS):
                raise ValueError("Invalid MobileGym reward mode or model")
            schema = 4 if reward_mode == "verified" else 2
            if (not descriptions or {r["task_id"]: r for r in supplied} != fixed.tasks
                    or batch_size not in (None, 8) or group_size != 8 or perturbation_type is not None):
                raise ValueError("MobileGym requires the fixed 160 instances and 8 × 8 batches")
            plan = list(fixed.batches.values())
            fingerprint = fixed.fingerprint
            con.execute("CREATE TABLE IF NOT EXISTS mobilegym_split (schema_version INTEGER, credit_v2_from INTEGER)")
            if old:
                saved_schema = con.execute("SELECT schema_version FROM mobilegym_split").fetchall()
                if len(saved_schema) != 1 or saved_schema[0][0] not in ((3, 4) if schema == 4 else (2,)):
                    raise ValueError("Reward mode differs from existing queue; use a separate run directory")
                existing = [(uid, k, json.loads(ids)) for uid, k, ids in con.execute(
                    "SELECT batch_id,kind,tasks FROM batches ORDER BY idx")]
                if existing != [(uid, k, ids) for uid, (k, ids) in fixed.batches.items()]:
                    raise ValueError("Saved MobileGym queue differs from the fixed batch plan")
            else:
                con.execute("INSERT INTO mobilegym_split VALUES(?,?)", (schema, 1 if schema == 4 else None))
        else:
            rng = random.Random(seed)
            if schedule == "mixed":
                per_type = batch_size or perturbation_config()["tasks_per_type_per_batch"]
                plan = _mixed_plan(catalog, per_type, rng)
            else:
                size = batch_size or 32
                plan = []
                for kind, tasks in catalog.items():
                    shuffled = list(tasks)
                    rng.shuffle(shuffled)
                    plan.extend((kind, shuffled[start:start+size]) for start in range(0, len(shuffled), size))
            fingerprint = hashlib.sha256(json.dumps([plan, group_size]).encode()).hexdigest()
        if old and old["fingerprint"] != fingerprint:
            raise ValueError("Database already contains a different plan; choose a new --db")
        if descriptions:
            saved = dict(con.execute("SELECT task_id, description FROM task_descriptions"))
            if saved and saved != descriptions:
                raise ValueError("Task descriptions changed for an existing queue; choose a new --db")
            if not saved:
                con.executemany("INSERT INTO task_descriptions VALUES(?,?)", descriptions.items())
        if not old:
            con.execute("INSERT INTO config VALUES(?,?,?)", (fingerprint, group_size, backbone.key))
            con.executemany("INSERT INTO batches(idx,batch_id,kind,tasks) VALUES(?,?,?,?)",
                            [(i, f"b{i:05d}", k, json.dumps(t)) for i, (k, t) in enumerate(plan, 1)])
    return {"schedule": schedule, "batches": len(plan), "task_conditions": sum(len(t) for _, t in plan),
            "group_size": group_size}


def _meta(con, row):
    if not row:
        raise KeyError("No such batch")
    uid = row["batch_id"]
    stored = json.loads(row["tasks"])
    mixed = row["kind"] is None
    tasks = list(stored)
    assignments = stored if mixed else dict.fromkeys(tasks, row["kind"])
    received = {r[0] for r in con.execute("SELECT task FROM groups_data WHERE batch_id=?", (uid,))}
    config = con.execute("SELECT * FROM config").fetchone()
    backbone = _queue_model(config)
    status = ("trained" if row["published"] else "pending" if not row["policy"]
              else "ready" if len(received) == len(tasks) else "collecting")
    split = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='mobilegym_split'").fetchone()
    meta = dict(batch_id=uid, schedule="split" if split else "mixed" if mixed else "serial", task_ids=tasks,
                perturbation_by_task=assignments, missing_task_ids=[t for t in tasks if t not in received],
                received=len(received), group_size=config["group_size"], model_key=backbone.key,
                model=backbone.served_name(row["policy"]) if row["policy"] else None,
                policy_version=row["policy"], published_version=row["published"], status=status)
    if split:
        meta["input_fingerprint"] = config["fingerprint"]
        split_config = con.execute("SELECT * FROM mobilegym_split").fetchone()
        schema = split_config["schema_version"]
        if schema not in (2, 3, 4):
            raise ValueError("Unknown MobileGym queue schema")
        meta["reward_mode"] = "legacy" if schema == 2 else "verified"
        if schema == 4:
            start = split_config["credit_v2_from"]
            if type(start) is not int or not 1 <= start <= 240:
                raise ValueError("Invalid credit boundary")
            if row["idx"] >= start:
                meta["credit_version"] = "verified_v2"
                meta["credit_v2_from"] = start
    if not mixed:
        meta["perturbation_type"] = row["kind"]
    return meta


def enable_credit_v2(db):
    """One-way switch on an idle verified queue. Historical batches retain v1."""
    import fcntl
    with Path(db).with_name("online.lock").open("a") as online, Path(str(db)+".train.lock").open("a") as train:
        for lock in (online, train):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with transaction(db, write=True) as con:
            if [tuple(x) for x in con.execute("SELECT * FROM mobilegym_split")] != [(3,)]:
                raise ValueError("Expected a verified v1 queue")
            rows = con.execute("SELECT * FROM batches ORDER BY idx").fetchall()
            start = 1 + sum(row["published"] is not None for row in rows)
            if len(rows) != 240 or start > len(rows):
                raise ValueError("Invalid or finished training plan")
            for i, row in enumerate(rows, 1):
                expected = ("base" if i == 1 else f"policy-b{i-1:05d}", f"policy-b{i:05d}")
                if row["idx"] != i or row["batch_id"] != f"b{i:05d}" or (
                        row["policy"], row["published"]) != (expected if i < start else (None, None)):
                    raise ValueError("Switch credit only between completed and unopened batches")
            for table in ("decisions", "groups_data", "judgments", "judgment_parts"):
                if con.execute(f"SELECT 1 FROM {table} WHERE batch_id >= ? LIMIT 1", (f"b{start:05d}",)).fetchone():
                    raise ValueError("Future batch already has samples")
            con.execute("ALTER TABLE mobilegym_split ADD COLUMN credit_v2_from INTEGER")
            con.execute("UPDATE mobilegym_split SET schema_version=4,credit_v2_from=?", (start,))
            return start


def open_batch(db, policy_version):
    with transaction(db, write=True) as con:
        row = con.execute("SELECT * FROM batches WHERE published IS NULL ORDER BY idx LIMIT 1").fetchone()
        if not row:
            return {"status": "complete"}
        prev = con.execute("SELECT published FROM batches WHERE idx=?", (row["idx"]-1,)).fetchone()
        expected = prev[0] if prev else "base"
        if expected != policy_version or (row["policy"] and row["policy"] != policy_version):
            raise ValueError(f"Expected policy {expected!r}")
        con.execute("UPDATE batches SET policy=? WHERE idx=?", (policy_version, row["idx"]))
        return _meta(con, con.execute("SELECT * FROM batches WHERE idx=?", (row["idx"],)).fetchone())


def current(db):
    with transaction(db) as con:
        row = con.execute("SELECT * FROM batches WHERE policy IS NOT NULL ORDER BY idx DESC LIMIT 1").fetchone()
        if not row:
            return {"status": "unopened"}
        result = _meta(con, row)
        result["max_context"] = MAX_CONTEXT
        result["batch_index"] = row["idx"]
        result["total_batches"] = con.execute("SELECT COUNT(*) FROM batches").fetchone()[0]
        if result["status"] == "trained" and result["batch_index"] == result["total_batches"]:
            result["status"] = "complete"
        return result


def record_chat(db, payload, endpoint, media_root):
    meta = current(db)
    if meta["status"] != "collecting":
        raise ValueError("Open a collecting batch before requesting decisions")
    result, step = forward_chat(payload, meta["policy_version"], endpoint, media_root,
                                backbone=BACKBONES[meta["model_key"]])
    if meta["schedule"] == "split":
        step["sampling_seed"] = payload.get("seed")
    raw = json.dumps(step, separators=(",", ":"), allow_nan=False).encode()
    with transaction(db, write=True) as con:
        row = con.execute("SELECT * FROM batches WHERE batch_id=?", (meta["batch_id"],)).fetchone()
        if _meta(con, row)["status"] != "collecting":
            raise ValueError("Batch closed while the request was in flight")
        con.execute("INSERT INTO decisions(completion_id, batch_id, policy, answer, replay) VALUES(?,?,?,?,?)",
                    (result["id"], meta["batch_id"], meta["policy_version"],
                     result["choices"][0]["message"]["content"], raw))
    return result


def _bind_decisions(con, uid, group):
    """Bind the exact response IDs atomically with acceptance of their rollout group."""
    bound, seen = [], set()
    for index, rollout in enumerate(group["rollouts"], 1):
        ids = rollout.get("completion_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError("Send one ordered completion_ids list per rollout")
        texts = []
        for cid in ids:
            if not isinstance(cid, str) or not cid or cid in seen:
                raise ValueError("Invalid or repeated completion ID")
            seen.add(cid)
            row = con.execute("""SELECT answer, task FROM decisions
                WHERE completion_id=? AND batch_id=? AND policy=?""",
                (cid, uid, group["policy_version"])).fetchone()
            if not row or row["task"] not in (None, group["task_id"]):
                raise ValueError(f"Unknown, stale or already assigned completion: {cid}")
            texts.append(row["answer"])
        if "steps" in rollout and rollout["steps"] != texts:
            raise ValueError(f"Rollout {index}: steps differ from recorded model responses")
        bound.append({**rollout, "rollout_id": rollout.get("rollout_id", f"{group['task_id']}-{index}"),
                      "steps": texts})
    con.executemany("UPDATE decisions SET task=? WHERE completion_id=?",
                    ((group["task_id"], cid) for cid in seen))
    return {**group, "rollouts": bound}


def load_replays(db, uid, group):
    with transaction(db) as con:
        backbone = _queue_model(con.execute("SELECT * FROM config").fetchone())
        rows = con.execute("SELECT completion_id, answer, replay FROM decisions WHERE batch_id=? AND task=?",
                           (uid, group["task_id"])).fetchall()
    by_id = {}
    for row in rows:
        step = json.loads(row["replay"])
        if backbone == GUI_OWL:
            # An already running recorder may have marked the entire response as action.
            # Derive roles from the original IDs in memory, leaving the stored replay intact.
            step["token_roles"] = response_roles(step["response_ids"], row["answer"], backbone.path)
        by_id[row["completion_id"]] = step
    expected = {cid for rollout in group["rollouts"] for cid in rollout["completion_ids"]}
    if expected != by_id.keys():
        raise ValueError(f"Recorded decisions differ from submitted IDs for {group['task_id']}")
    return by_id


def load_judgment(db, uid, group, *, profile=None):
    """Check cache compatibility before launching any external requests."""
    key = (uid, group["task_id"])
    with transaction(db) as con:
        row = con.execute("SELECT payload FROM judgments WHERE batch_id=? AND task=?", key).fetchone()
    if row:
        cached = json.loads(row[0])
        if any(cached.get(key) != group.get(key) for key in ("task_id", "perturbation_type", "policy_version")):
            raise ValueError(f"Cached judgment differs from the assignment for {group['task_id']}")
        if cached.get("judge_profile") != profile:
            raise ValueError(f"Batch {uid} already has scores using {cached.get('judge_profile') or 'text only'}. "
                             "Use the same --judge-images, JUDGE_MODEL, judge prompts and perturbation data.")
        return cached
    return None


def load_judgment_parts(db, uid, fingerprints):
    """Check every unfinished group before sending any paid requests."""
    with transaction(db, write=True) as con:
        # A standalone trainer can resume a database created before per-role caching.
        _judgment_parts_table(con)
        rows = con.execute("SELECT * FROM judgment_parts WHERE batch_id=?", (uid,)).fetchall()
    parts = {}
    for row in rows:
        task, rid, role = row["task"], row["rollout_id"], row["role"]
        if fingerprints.get(task) != row["fingerprint"]:
            raise ValueError(f"{uid} task={task} already has scores with different inputs or judge settings")
        parts[task, rid, role] = json.loads(row["payload"])
    return parts


def store_judgment_part(db, uid, task, rid, role, fingerprint, result):
    """One validated verdict per transaction. A null verdict is still a completed call."""
    raw = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
    with transaction(db, write=True) as con:
        con.execute("""INSERT INTO judgment_parts
                       (batch_id, task, rollout_id, role, fingerprint, payload) VALUES(?,?,?,?,?,?)""",
                    (uid, task, rid, role, fingerprint, raw))


def store_judgment(db, uid, judged, *, profile=None):
    """Only the coordinator writes a complete, ordered group to SQLite."""
    key = (uid, judged["task_id"])
    # Cache metadata is set by the trainer, never by a sampler-provided field.
    judged.pop("judge_profile", None)
    if profile is not None:
        judged["judge_profile"] = profile
    raw = json.dumps(judged, ensure_ascii=False, allow_nan=False).encode()
    with transaction(db, write=True) as con:
        con.execute("INSERT INTO judgments VALUES(?,?,?)", (*key, raw))
        # Compact only after the complete group is durable in the same transaction.
        con.execute("DELETE FROM judgment_parts WHERE batch_id=? AND task=?", key)
    return judged


def put_group(db, uid, group):
    with transaction(db) as con:
        meta = _meta(con, con.execute("SELECT * FROM batches WHERE batch_id=?", (uid,)).fetchone())
    if not isinstance(group, dict) or not isinstance(group.get("rollouts"), list) or not group["rollouts"]:
        raise ValueError("Expected a rollout group")
    task = group.get("task_id")
    if meta["status"] == "pending":
        raise ValueError("Batch has not been opened")
    if task not in meta["task_ids"]:
        raise ValueError("Task differs from assignment")
    # Each task appears at most once per batch, so the server owns both labels.
    assigned = dict(perturbation_type=meta["perturbation_by_task"][task], policy_version=meta["policy_version"])
    if any(key in group and group[key] != value for key, value in assigned.items()):
        raise ValueError("Task, perturbation type or policy version differs from assignment")
    group = {**group, **assigned}
    first_rollout = group["rollouts"][0]
    if not isinstance(first_rollout, dict):
        raise ValueError("Each rollout must be an object")
    recorded = "completion_ids" in first_rollout
    if meta["schedule"] == "split" and (not recorded or "mobilegym" not in group):
        raise ValueError("MobileGym requires recorded responses and browser state evidence")
    if not recorded and "success" not in first_rollout and ("reward" in first_rollout or "rewards" in first_rollout):
        raise ValueError("Text rollouts need completion_ids recorded through /v1/chat/completions")
    with transaction(db, write=True) as con:
        if recorded:
            description = con.execute("SELECT description FROM task_descriptions WHERE task_id=?",
                                      (task,)).fetchone()
            if description:
                group["task_desc"] = description[0]
            group = _bind_decisions(con, uid, group)
            if "mobilegym" in group:
                from .state_gt import validate_mobile_group
                validate_mobile_group(group, uid, con, meta["input_fingerprint"], meta["reward_mode"],
                                      meta.get("credit_version"))
        validate_group(group, group_size=meta["group_size"])
        raw = json.dumps(group, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        duplicate = con.execute("SELECT payload FROM groups_data WHERE batch_id=? AND task=?", (uid, task)).fetchone()
        if duplicate:
            if duplicate[0] != raw:
                raise ValueError("Conflicting second submission for the same task")
            return {"accepted": True, "duplicate": True}
        row = con.execute("SELECT * FROM batches WHERE batch_id=?", (uid,)).fetchone()
        if row["published"] or not row["policy"]:
            raise ValueError("Batch closed")
        first = con.execute("SELECT payload FROM groups_data WHERE batch_id=? LIMIT 1", (uid,)).fetchone()
        if first and ("completion_ids" in json.loads(first[0])["rollouts"][0]) != recorded:
            raise ValueError("Use the same rollout format for the entire batch")
        con.execute("INSERT INTO groups_data VALUES(?,?,?)", (uid, task, raw))
        return {"accepted": True, "duplicate": False}


def get_batch(db, uid, *, allow_collecting=False):
    with transaction(db) as con:
        meta = _meta(con, con.execute("SELECT * FROM batches WHERE batch_id=?", (uid,)).fetchone())
        if meta["status"] not in ("ready", "trained") and not (allow_collecting and meta["status"] == "collecting"):
            raise ValueError(f"Batch {uid} is {meta['status']}; missing {len(meta['missing_task_ids'])} groups")
        return meta, [json.loads(r[0]) for r in con.execute(
            "SELECT payload FROM groups_data WHERE batch_id=? ORDER BY task", (uid,))]


def mark_trained(db, uid, version):
    with transaction(db, write=True) as con:
        meta = _meta(con, con.execute("SELECT * FROM batches WHERE batch_id=?", (uid,)).fetchone())
        if meta["status"] not in ("ready", "trained") or meta["published_version"] not in (None, version):
            raise ValueError("Cannot publish this batch under that version")
        con.execute("UPDATE batches SET published=? WHERE batch_id=?", (version, uid))


def create_server(db, host, port, endpoint="http://127.0.0.1:8000/v1/chat/completions", media_root=MEDIA_ROOT,
                  *, policy_ready=None):
    with transaction(db, write=True) as con:
        _recording_tables(con)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, body):
            raw = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/batch":
                state = current(db)
                if state["status"] == "collecting" and policy_ready is not None and not policy_ready.is_set():
                    state["status"] = "loading"
                self.respond(200, state)
            else:
                self.respond(404, {"error": "Unknown route"})

        def do_POST(self):
            match = re.fullmatch(r"/v1/batches/(b[0-9]+)/groups", self.path)
            if not match and self.path != "/v1/chat/completions":
                return self.respond(404, {"error": "Unknown route"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 128 * 1024**2:
                    return self.respond(413, {"error": "Expected a nonempty JSON body of at most 128 MiB"})
                payload = json.loads(self.rfile.read(n))
                if match:
                    result = put_group(db, match[1], payload)
                else:
                    if policy_ready is not None and not policy_ready.is_set():
                        return self.respond(503, {"error": "Wait for a collecting batch"})
                    result = record_chat(db, payload, endpoint, media_root)
                self.respond(200, result)
            except HTTPError as exc:
                self.respond(exc.code, {"error": exc.read(2048).decode(errors="replace")})
            except (URLError, TimeoutError) as exc:
                self.respond(502, {"error": str(exc)})
            except KeyError as exc:
                self.respond(404, {"error": str(exc)})
            except (ValueError, TypeError, AttributeError, sqlite3.IntegrityError) as exc:
                self.respond(409, {"error": str(exc)})
    return RolloutServer((host, port), Handler)


def serve(db, host, port, endpoint="http://127.0.0.1:8000/v1/chat/completions", media_root=MEDIA_ROOT):
    with create_server(db, host, port, endpoint, media_root) as httpd:
        print(f"Rollout receiver on {host}:{port}", flush=True)
        httpd.serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init")
    init.add_argument("--catalog", type=Path, default=PROJECT / "tasks_sub.json")
    init.add_argument("--perturbation-type", help="Schedule only this type (default: all configured types)")
    init.add_argument("--seed", type=int, default=42)
    init.add_argument("--schedule", choices=("auto", "mixed", "serial", "split"), default="split")
    init.add_argument("--batch-size", type=int, help="Tasks per type per batch (mixed: 8, serial: 32)")
    init.add_argument("--group-size", type=int, default=8)
    opened = sub.add_parser("open")
    opened.add_argument("--policy-version", required=True)
    sub.add_parser("status")
    server = sub.add_parser("serve")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8011)
    server.add_argument("--vllm-url", default="http://127.0.0.1:8000/v1/chat/completions")
    server.add_argument("--media-root", type=Path, default=MEDIA_ROOT)
    a = p.parse_args()
    if a.cmd == "init":
        result = initialize(a.db, json.loads(a.catalog.read_text()), a.seed, a.batch_size, a.group_size,
                            perturbation_type=a.perturbation_type, schedule=a.schedule)
    else:
        if not a.db.is_file():
            p.error("Initialize the database first")
        if a.cmd == "serve":
            return serve(a.db, a.host, a.port, a.vllm_url, a.media_root)
        result = open_batch(a.db, a.policy_version) if a.cmd == "open" else current(a.db)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
