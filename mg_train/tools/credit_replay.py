"""Compare both credit versions on the same committed, state-verified rollouts. No model calls."""
from collections import Counter
import json
from pathlib import Path
import sqlite3

from uitars_gigpo.advantages import compute_batch_advantages
from uitars_gigpo.credit import BLOCKED, FORCED_PANELS, resolve
from uitars_gigpo.verified import apply_verified


def replay(root, limit=None):
    counts = Counter()
    with sqlite3.connect(f"file:{root}/queue.sqlite3?mode=ro", uri=True) as db:
        rows = db.execute("SELECT batch_id,published FROM batches WHERE published IS NOT NULL ORDER BY idx").fetchall()
        for uid, policy in rows[:limit]:
            report = json.loads((root/"checkpoints"/policy/"batch.json").read_text())
            groups = [json.loads(x[0]) for x in db.execute("SELECT payload FROM judgments WHERE batch_id=?", (uid,))]
            def score(version):
                return apply_verified(compute_batch_advantages(groups, expected_tasks=8, shared_anchor=True),
                                      version=version)
            old, new = score("verified_v1"), score("verified_v2")
            saved = old if report["spec"]["advantage_mode"] == "verified_v1" else new
            assert saved["verified"] == report["advantages"]["verified"], uid
            for key in ("raw_success", "corrected_success", "marker_adjustments", "invalid_steps"):
                assert old["verified"][key] == new["verified"][key]
            counts["batches"] += 1
            counts["success"] += new["verified"]["corrected_success"]
            for g1, g2 in zip(old["groups"], new["groups"], strict=True):
                kind = g1["perturbation_type"]
                for a,b in zip(g1["rollouts"],g2["rollouts"],strict=True):
                    assert a["reward"] == b["reward"] and a["A_E"] == b["A_E"]
                    counts["trajectories"] += 1
                    events = b["intervention"]["events"]
                    h = b["anchor"]
                    sol = resolve(kind,b["intervention"])
                    blocked = set(b["invalid_steps"]) | {e["step"] for e in events if e["event"] in BLOCKED}
                    if not b["reward"]: blocked.add(len(b["steps"]))
                    is_panel = kind in FORCED_PANELS and events[0]["event"]=="open" and sol.setup==h
                    quick = is_panel and sol.returned<=h+2
                    if quick: counts["prompt_panel_paths"]+=1
                    if quick and b["reward"]: counts["prompt_panel_wins"]+=1
                    direct = sol.returned == h and h not in blocked
                    if direct:
                        counts["direct_return"] += 1
                        counts["direct_return_wins"] += int(b["reward"])
                    for tag,rr in [("v1",a),("v2",b)]:
                        adv = {s["step"]:s["A_total"]["action"] for s in rr["step_advantages"]}
                        pos = adv[h]>0
                        counts[tag+"_direct_loss_negative"] += direct and not b["reward"] and adv[h]<0
                        counts[tag+"_direct_loss_positive"] += direct and not b["reward"] and pos
                        counts[tag+"_direct_win_positive"] += direct and b["reward"] and pos
                        counts[tag+"_positive_blocked"] += sum(adv[t]>0 for t in blocked)
                        counts[tag+"_unsupported_positive_anchor"] += pos and not b["reward"] and not b["verdict"]["hits"]
                        counts[tag+"_negative_panel_anchor"] += quick and adv[h]<0
                        counts[tag+"_winning_panel_positive"] += quick and b["reward"] and pos
                        counts[tag+"_forced_positive"] += kind in FORCED_PANELS and pos
                        counts[tag+"_positive_optional_open"] += sum(e["event"]=="open" and kind not in FORCED_PANELS
                                                                     and adv[e["step"]]>0 for e in events)
                        counts[tag+"_recovery_bonus"] += bool(rr["recovery"])
                    if b["recovery"]:
                        assert b["verdict"]["advanced"] and b["verdict"]["clean"]
                        assert b["reward"] or b["verdict"]["hits"]
                    assert not new["verified"]["blocked_positive"]
    return dict(counts)


if __name__ == "__main__":
    import sys
    print(json.dumps(replay(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else None), sort_keys=True))
