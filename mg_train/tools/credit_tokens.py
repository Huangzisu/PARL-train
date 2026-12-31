"""Audit the actual training masks, reusing stored token roles and verdicts, without a GPU."""
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

from uitars_gigpo import bridge, credit, train


def compare(root, index):
    uid = f"b{index:05d}"
    db = root / "queue.sqlite3"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        batch = con.execute("SELECT * FROM batches WHERE batch_id=?", (uid,)).fetchone()
        meta = bridge._meta(con, batch)
        groups = [json.loads(x[0]) for x in con.execute(
            "SELECT payload FROM groups_data WHERE batch_id=? ORDER BY task", (uid,))]
        judged = [json.loads(x[0]) for x in con.execute(
            "SELECT payload FROM judgments WHERE batch_id=? ORDER BY task", (uid,))]
        replays = {cid: {"token_roles": json.loads(raw)["token_roles"]} for cid, raw in con.execute(
            "SELECT completion_id,replay FROM decisions WHERE batch_id=? AND task IS NOT NULL", (uid,))}
    report = json.loads((root / "checkpoints" / batch["published"] / "batch.json").read_text())
    assert set(replays) == {cid for g in groups for rr in g["rollouts"] for cid in rr["completion_ids"]}
    blocked, wins = set(), set()
    for g in groups:
        kind = g["perturbation_type"]
        for rr in g["rollouts"]:
            h, ids, trace = rr["anchor"], rr["completion_ids"], rr["intervention"]
            block = set(rr["invalid_steps"]) | {e["step"] for e in trace["events"] if e["event"] in credit.BLOCKED}
            if not rr["reward"]:
                block.add(len(ids))
            blocked.update(ids[t-1] for t in block)
            if kind in credit.FORCED_PANELS and rr["reward"] and credit.resolve(kind, trace).setup == h:
                wins.add(ids[h-1])

    args = train.parse_args(["--db", str(db), "--batch-id", uid, "--shared-anchor", "--nokl"])
    result = dict(batch=uid, kind=kind, panel_wins=len(wins))
    for version in ("verified_v1", "verified_v2"):
        with patch.object(train, "judge_recorded", return_value=(dict(replays), judged)):
            rows, _ = train.prepare_recorded(args, dict(meta, credit_version=version), groups)
        train.set_loss_denominators(rows, use_kl_loss=False)
        kept, replay = train.select_for_replay(rows)
        if version == report["spec"]["advantage_mode"]:
            for key in ("replay_tokens", "replay_steps"):
                assert report["advantages"][key] == replay[key], (uid, key)

        def positive(ids):
            return sum(int(m and a > 0) for row in kept if row["completion_id"] in ids
                       for m, a in zip(row["loss_mask"], row["advantages"], strict=True))

        result[version] = dict(**replay, blocked_positive_tokens=positive(blocked),
                               panel_positive_tokens=positive(wins))
        assert not result[version]["blocked_positive_tokens"]
    return result


if __name__ == "__main__":
    print(json.dumps([compare(Path(sys.argv[1]), int(i)) for i in sys.argv[2:]], indent=2))
