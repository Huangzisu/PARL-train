"""Reschedule only unopened MobileGym batches. Keep 96 distinct tasks per round."""
from collections import defaultdict
from dataclasses import replace
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3


def shuffled(plan, frozen, seed):
    if type(frozen) is not int or not 0 <= frozen < len(plan.batches) or type(seed) is not int:
        raise ValueError("Invalid shuffle boundary or seed")
    rng = random.Random(seed)
    slots = [(kind, list(ids)) for kind, ids in plan.batches.values()]
    # Leave each variant and its eight trigger times in its original slot.
    # Swapping task IDs within a type preserves the full material distribution.
    pools = defaultdict(list)
    seen = [set() for _ in range(len(slots) // 12)]
    for i, (kind, ids) in enumerate(slots):
        seen[i // 12].update(ids)
        if i >= frozen:
            pools[kind].extend((i, j) for j in range(len(ids)))
    for pool in pools.values():
        for _ in range(10 * len(pool)):
            (i, j), (k, l) = rng.choices(pool, k=2)
            a, b = slots[i][1][j], slots[k][1][l]
            left, right = seen[i // 12], seen[k // 12]
            if left is not right:
                if a in right or b in left:
                    continue
                left.remove(a)
                left.add(b)
                right.remove(b)
                right.add(a)
            slots[i][1][j], slots[k][1][l] = b, a
    conditions = {}
    for (kind, old), (_, new) in zip(plan.batches.values(), slots, strict=True):
        for a, b in zip(old, new, strict=True):
            conditions[b, kind] = plan.conditions[a, kind]
    if conditions.keys() != plan.conditions.keys():
        raise ValueError("Lost task × perturbation coverage")
    for start in range(0, len(slots), 12):
        pos = max(start, frozen)
        end = start + 12
        if pos < end:
            block = slots[pos:end]
            rng.shuffle(block)
            if pos and len(block) > 1 and block[0][0] == slots[pos-1][0]:
                block[0], block[1] = block[1], block[0]
            slots[pos:end] = block
        group = slots[start:end]
        if len({k for k, _ in group}) != 12 or len({t for _, ids in group for t in ids}) != 96:
            raise ValueError("Invalid shuffle round")
    batches = dict(zip(plan.batches, slots, strict=True))
    config = dict(version=1, base=plan.fingerprint, frozen=frozen, seed=seed)
    inputs = [config, batches, sorted(conditions.items())]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return replace(plan, fingerprint=digest, batches=batches, conditions=conditions), dict(config, fingerprint=digest)


def migrate(root, seed):
    """Run only with the online controller stopped, never reset an open batch."""
    from .fixed_plan import read_plan
    db = root / "queue.sqlite3"
    manifest = root / "shuffle.json"
    if os.getenv("MG_SHUFFLE_PLAN") or manifest.exists() or not db.is_file():
        raise ValueError("Expected an existing, unshuffled run")
    base = read_plan()
    with (root / "online.lock").open("a") as lock, Path(str(db) + ".train.lock").open("a") as train:
        for stream in (lock, train):
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        con = sqlite3.connect(db)
        try:
            con.execute("BEGIN IMMEDIATE")
            if con.execute("SELECT * FROM config").fetchall() != [(base.fingerprint, 8, "ui-tars")] or (
                    con.execute("SELECT schema_version FROM mobilegym_split").fetchall() not in ([(3,)], [(4,)])):
                raise ValueError("Expected original verified UI-TARS queue")
            rows = con.execute("SELECT idx,batch_id,kind,tasks,policy,published FROM batches ORDER BY idx").fetchall()
            frozen = 0
            for i, (row, (uid, (kind, ids))) in enumerate(zip(rows, base.batches.items(), strict=True), 1):
                idx, batch, typ, tasks, policy, published = row
                if (idx, batch, typ, json.loads(tasks)) != (i, uid, kind, ids):
                    raise ValueError("Queue drift")
                if policy is not None:
                    if frozen != i-1 or policy != (rows[i-2][5] if i > 1 else "base"):
                        raise ValueError("Invalid policy chain")
                    frozen = i
                if published is not None and (policy is None or published != "policy-" + uid):
                    raise ValueError("Invalid published checkpoint")
            for table in ("decisions", "groups_data", "judgments", "judgment_parts"):
                if con.execute(f"SELECT 1 FROM {table} WHERE batch_id > ? LIMIT 1", (f"b{frozen:05d}",)).fetchone():
                    raise ValueError("Unopened batch already contains data")
            plan, config = shuffled(base, frozen, seed)
            changed = con.executemany("UPDATE batches SET kind=?,tasks=? WHERE batch_id=? AND policy IS NULL "
                                      "AND published IS NULL", [(kind, json.dumps(ids), uid)
                                      for uid, (kind, ids) in list(plan.batches.items())[frozen:]])
            if changed.rowcount != len(rows) - frozen:
                raise ValueError("Unexpected pending batch count")
            con.execute("UPDATE config SET fingerprint=?", (plan.fingerprint,))
            with manifest.open("x") as out:
                json.dump(config, out, indent=2)
            try:
                con.commit()
            except Exception:
                manifest.unlink()
                raise
            return config
        finally:
            con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(migrate(args.run_dir, args.seed)))
