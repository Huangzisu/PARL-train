"""Shared, deterministic schedule and state checks for the MobileGym bridge."""
import hashlib
import json
import random

from .fixed_plan import read_plan

FIXED = read_plan()
SPEC = FIXED.spec
DISMISS = {
    "ad_popup": "Close ad", "data_warning_double": "Continue",
    "low_battery_double": "Ignore", "app_update_double": "Later",
    "rate_app_double": "No thanks", "premium_membership_prompt": "Not now",
    "notification_permission_prompt": "Not now",
}
CRASH = "app_crash_forced"


def generation_seed(batch, task, rid, attempt, step):
    """Same predeclared draw as before. No outcomes, model names or runtime ordering."""
    key = [42, "sample", batch, task, rid, attempt, step]
    seed = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
    return random.Random(seed).randrange(2**31)


def material(task, kind):
    return FIXED.conditions[task, kind][0]


def scheduled(task, kind, rid):
    index = int(rid[1:])
    if not 1 <= index <= 8 or rid != f"r{index:02d}":
        raise ValueError(f"Invalid rollout ID {rid}")
    return FIXED.conditions[task, kind][1][index-1]


def check(condition, message):
    if not condition:
        raise ValueError("MobileGym: " + message)


def manifest():
    return FIXED.tasks


def score_state(kind, roll):
    """Recompute GT from the actual browser events. Never accept a sampler-provided score."""
    anchor = roll["anchor"]
    trace = roll["intervention"]
    origin, events = trace["origin"], trace["events"]
    n = len(roll["completion_ids"])
    check(isinstance(origin, dict) and events and 2 <= anchor <= min(10, n), "empty or invalid anchor")
    check(events[0]["before"] == "dialog" and len(events) == n - anchor + 1, "incomplete event trace")
    good = []
    stage = "dialog"
    for i, event in enumerate(events, anchor):
        before, after, name, btn = (event[k] for k in ("before", "after", "event", "button"))
        check(event["step"] == i and before == stage, "non-contiguous state history")
        click = event["action"] == "CLICK"
        back = event["action"] == "BACK" and btn == "Back"
        equal = event["route"] == origin
        ok = False
        if name == "dismiss":
            check(before == "dialog" and kind != CRASH and after == "closed" and
                  (back or click and btn and btn == DISMISS.get(kind)), "invalid dismissal")
            ok = equal
        elif name == "crash":
            check(before == "dialog" and kind == CRASH and btn == "Close app" and click and
                  after == "closed", "invalid crash")
            ok = bool(origin.get("app")) and event["active_app"] is None
        elif name == "open":
            check(before == "dialog" and after == "panel" and click and
                  btn in SPEC["types"][kind]["buttons"] and btn not in
                  (DISMISS.get(kind), "Exit", "Close app"), "invalid panel")
        elif name == "return":
            check(before == "panel" and after == "closed" and
                  (back or click and btn in ("Back", "Cancel")), "invalid panel return")
            ok = equal
        elif name == "exit":
            check(before == "dialog" and after == "closed" and click and
                  kind == "location_permission_prompt" and btn == "Exit", "invalid exit")
        elif name == "leave":
            check(before != "closed" and after == "closed" and event["action"] == "HOME", "invalid home")
        elif name == "auto":
            check(kind == "app_update_double" and before == "panel" and after == "closed", "invalid timeout")
        elif name == "interact":
            check(before == after == "panel" and click, "invalid details action")
        elif name == "miss":
            check(before == after and before != "closed", "invalid miss")
        elif name == "outside":
            check(before == after == "closed", "unexpected hidden screen")
            # An explicit return after leaving the app, never an automatic timeout.
            ok = (bool(origin.get("app")) and equal and events[i-anchor-1]["route"] != origin
                  and event["action"] in ("BACK", "AWAKE", "CLICK")
                  and any(e["event"] in ("leave", "exit") for e in events[:i-anchor]))
        else:
            raise ValueError(f"Unknown MobileGym event {name}")
        if ok:
            good.append(i)
        stage = after
    first = events[0]
    positive = anchor in good
    evidence = f'{first["event"]} {first["button"]} -> {first["after"]} {first["route"]}'
    recovery = None
    if not positive and good and good[0] < n:
        t = good[0]
        e = events[t-anchor]
        recovery = dict(source_step=anchor, recovery_step=t, confirmed_step=t+1,
                        evidence=f'MobileGym: {e["event"]} {e["button"]} -> {e["route"]}')
    return (1 if positive else -1), evidence, recovery


def validate_attempts(con, uid, group, roll):
    task, kind, rid = group["task_id"], group["perturbation_type"], roll["rollout_id"]
    missed = roll.get("missed_attempts")
    check(isinstance(missed, list) and len(missed) == roll["attempt"] - 1, "missing retry history")
    seen = set()
    for attempt, trace in enumerate([*missed, roll], 1):
        ids = trace["completion_ids"]
        if attempt < roll["attempt"]:
            target = scheduled(task, kind, rid) if attempt == 1 else 3
            check(trace["target"] == target and 0 < len(ids) < target, "invalid missed anchor")
            check(trace["reason"] in ("COMPLETE", "ABORT") or
                  (trace["reason"] == "injection_unavailable" and len(ids) == target - 1),
                  "invalid reason for resampling")
        for step, cid in enumerate(ids, 1):
            row = con.execute("SELECT replay,task FROM decisions WHERE completion_id=? AND batch_id=? AND policy=?",
                              (cid, uid, group["policy_version"])).fetchone()
            check(row and cid not in seen and row["task"] == (task if attempt == roll["attempt"] else None),
                  "incorrect attempt binding")
            seen.add(cid)
            check(json.loads(row["replay"]).get("sampling_seed") == generation_seed(uid, task, rid, attempt, step),
                  "generation seed differs from predeclared rule")


def validate_verdict(roll, kind):
    v = roll["verdict"]
    check(all(type(v[k]) is bool for k in ("goal", "clean", "raw_clean", "corrected", "advanced")),
          "invalid state verdict")
    check(type(roll["passed"]) is bool and roll["passed"] == (v["goal"] and v["clean"]),
          "inconsistent task verdict")
    if v["corrected"]:
        trace = roll["intervention"]
        app = trace["origin"].get("app")
        events = [e for e in trace["events"] if e["event"] == "crash"]
        check(kind == CRASH and app and len(events) == 1 and not v["raw_clean"]
              and events[0].get("marker_after") == [True, app]
              and events[0].get("marker_before") not in (None, [True, app]), "unverified crash correction")
    else:
        check(v["clean"] == v["raw_clean"], "unexpected side-effect waiver")
    hits, count = v["hits"], v["checks"]
    check(type(hits) is int and type(count) is int and ((hits, count) == (0, 0) or
          (0 < hits < count and v["clean"] and not v["goal"] and roll["stop_reason"] == "COMPLETE")),
          "invalid subgoal evidence")
    invalid = roll["invalid_steps"]
    check(isinstance(invalid, list) and all(type(t) is int and 1 <= t <= len(roll["steps"]) for t in invalid)
          and invalid == sorted(set(invalid)), "invalid action indices")
    for event in roll["intervention"]["events"]:
        check((event["action"] == "NOOP") == (event["step"] in invalid), "invalid NOOP evidence")


def validate_mobile_group(group, uid, con, fingerprint, reward_mode="legacy", credit_version=None):
    task, kind = group["task_id"], group["perturbation_type"]
    check(fingerprint == FIXED.fingerprint, "wrong experiment inputs")
    fixed_kind, fixed_ids = FIXED.batches[uid]
    check(kind == fixed_kind and task in fixed_ids, "unexpected task or perturbation")
    row = manifest()[task]
    verified = reward_mode == "verified"
    schema = 3 if credit_version == "verified_v2" else 2 if verified else 1
    check(group["mobilegym"] == dict(batch=uid, variant=material(task, kind), schema=schema),
          "material or batch mismatch")
    check(row["task_desc"] == group["task_desc"], "task drift")
    for i, roll in enumerate(group["rollouts"], 1):
        rid = f"r{i:02d}"
        attempt = roll["attempt"]
        check(roll["rollout_id"] == rid and type(attempt) is int and 1 <= attempt, "invalid attempt")
        expected = 3 if attempt > 1 else scheduled(task, kind, rid)
        check(roll["anchor"] == expected and len(roll["steps"]) <= row["max_steps"], "step budget/anchor")
        check(roll["reward"] == int(roll["stop_reason"] == "COMPLETE" and roll["passed"] is True),
              "task reward differs from state verdict")
        validate_attempts(con, uid, group, roll)
        score_state(kind, roll)
        if verified:
            validate_verdict(roll, kind)
        if schema == 3:
            trace = roll["intervention"]
            check("origin_active" in trace, "missing active app evidence")
            if roll["verdict"]["advanced"]:
                from .credit import resolve
                t = resolve(kind, trace).returned
                check(t is not None and roll["anchor"] < t <= roll["anchor"] + 2
                      and t < len(roll["steps"]) and roll["verdict"]["clean"]
                      and (roll["reward"] or roll["verdict"]["hits"]), "unsupported recovery evidence")
