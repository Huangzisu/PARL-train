"""Bounded MobileGym state shaping. Language labels are diagnostics, never training targets."""
from statistics import fmean, pstdev
from .state_gt import CRASH, score_state, validate_verdict

# In an 8-way binary group the smallest nonzero |episode advantage| is ~0.378.
# No local term may reverse it. Partial credit is used only for all-failure groups.
ANCHOR_CAP = 0.35
RECOVERY_CAP = 0.12
PARTIAL_CAP = 0.15


def return_step(kind, roll):
    """Only a prompt, explicit return to the original application and route, once."""
    trace = roll["intervention"]
    origin = trace["origin"]
    app = origin.get("app")
    if not app:
        return None
    events = trace["events"]
    for i, e in enumerate(events[:3]):
        if e["event"] in ("exit", "leave", "auto", "interact"):
            return None
        if e["after"] != "closed":
            continue
        if kind == CRASH:
            if not i or events[0]["event"] != "crash" or e["action"] not in ("CLICK", "AWAKE", "BACK"):
                continue
        elif e["event"] not in ("dismiss", "return"):
            return None
        if e["route"] == origin and e["active_app"] == app:
            return e["step"]
        if kind != CRASH:
            break
    return None


def apply_verified(scored, *, version="verified_v1"):
    """Replace the legacy step advantages before token alignment. Keep both reward series."""
    if version not in ("verified_v1", "verified_v2"):
        raise ValueError("Unknown credit version")
    v2 = version == "verified_v2"
    segments = []
    values = []
    stats = dict(raw_success=0, corrected_success=0, marker_adjustments=0, dirty=0,
                 partial=0, invalid_steps=0, returned_in_three=0, wrong_positive=0,
                 zero_episode_groups=0, partial_groups=0, first_correct=0)
    if v2:
        from .credit import assign
        stats.update(credit_version=2, panel_open=0, panel_verified=0, panel_verified_wins=0,
                     panel_positive=0, resolved=0, multi_step=0, anchor_positive=0, anchor_negative=0,
                     anchor_without_progress_positive=0, blocked_positive=0, resolved_negative=0)
    for group in scored["groups"]:
        kind = group["perturbation_type"]
        rolls = group["rollouts"]
        for roll in rolls:
            validate_verdict(roll, kind)
        partial = [r["verdict"]["hits"] / max(1, r["verdict"]["checks"]) for r in rolls]
        all_failed = not any(r["reward"] for r in rolls)
        stats["zero_episode_groups"] += int(len({r["reward"] for r in rolls}) == 1)
        stats["partial_groups"] += int(all_failed and len(set(partial)) > 1)
        for roll, progress in zip(rolls, partial):
            action, _, _ = score_state(kind, roll)
            if action != roll["anchor_scores"]["action"]:
                raise ValueError("Action label differs from browser evidence")
            v = roll["verdict"]
            anchor = roll["anchor"]
            win = bool(roll["reward"])
            raw_win = roll["stop_reason"] == "COMPLETE" and v["goal"] and v["raw_clean"]
            if win != (roll["stop_reason"] == "COMPLETE" and v["goal"] and v["clean"]):
                raise ValueError("Invalid verified reward")
            # Terminal checks count once per rollout, never once per repeated page visit.
            tie = PARTIAL_CAP * (progress - fmean(partial)) if all_failed else 0.
            if v2:
                local, returned, recovered = assign(roll, kind, progress, tie, stats, ANCHOR_CAP, RECOVERY_CAP)
            else:
                returned = return_step(kind, roll)
                recovered = (returned is not None and returned > anchor and returned < len(roll["steps"])
                             and (win or progress > 0) and v["clean"] and v["advanced"])
                local = 0.
                if action < 0:
                    local = -ANCHOR_CAP
                elif kind != CRASH and v["clean"] and returned == anchor:
                    local = ANCHOR_CAP
            values.append(local)
            stats["raw_success"] += int(raw_win)
            stats["corrected_success"] += int(win)
            stats["marker_adjustments"] += int(v["corrected"])
            stats["dirty"] += int(not v["clean"])
            stats["partial"] += int(progress > 0)
            stats["invalid_steps"] += len(roll["invalid_steps"])
            stats["returned_in_three"] += int(returned is not None)
            stats["first_correct"] += int(action > 0)
            roll["A_S"] = dict.fromkeys(("thought", "action"), local)
            roll["step_advantages"][anchor-1].update(R_pert=local, A_pert=local, A_S=roll["A_S"])
            roll["partial_advantage"] = tie
            roll["recovery"] = None
            if recovered:
                roll["recovery"] = dict(source_step=anchor, recovery_step=returned, confirmed_step=returned+1)
                segments.append(dict(task_id=group["task_id"], rollout_id=roll["rollout_id"],
                                     perturbation_type=kind, **roll["recovery"]))
            if v2:
                continue
            blocked = set(roll["invalid_steps"])
            blocked.update(e["step"] for e in roll["intervention"]["events"]
                           if e["event"] in ("miss", "interact", "leave", "exit", "auto"))
            for step in roll["step_advantages"]:
                t = step["step"]
                at_anchor = t == anchor
                bonus = RECOVERY_CAP if recovered and t == returned else 0.
                step["loss_group"] = "anchor" if at_anchor else "recovery" if bonus else "normal"
                step["R_rec"] = bonus
                # Never credit a wrong action merely because a later step fixed it.
                total = roll["A_E"] + (local if at_anchor else tie + bonus)
                if at_anchor:
                    if action < 0:
                        total = min(0., total)
                    if kind == CRASH and not win:
                        total = min(0., total)
                if t in blocked:
                    total = min(0., total)
                if not win and t == len(roll["steps"]):
                    total = min(0., total)
                if at_anchor and action < 0 and total > 0:
                    stats["wrong_positive"] += 1
                step["A_total"] = dict.fromkeys(("thought", "action"), total)
    scored["recovery_segments"] = segments
    scored["recovery_candidates"] = sum(r["anchor_scores"]["action"] < 0 or g["perturbation_type"] == CRASH
                                       for g in scored["groups"] for r in g["rollouts"])
    stats["raw_success_rate"] = stats["raw_success"] / len(values)
    stats["corrected_success_rate"] = stats["corrected_success"] / len(values)
    stats["return_rate"] = stats["returned_in_three"] / len(values)
    stats["first_correct_rate"] = stats["first_correct"] / len(values)
    stats["local_mean"] = fmean(values)
    stats["local_std"] = pstdev(values)
    if v2:
        stats["resolved_rate"] = stats["resolved"] / len(values)
        if stats["blocked_positive"] or stats["resolved_negative"] or stats["wrong_positive"]:
            raise ValueError("Invalid interaction credit")
    scored["verified"] = stats
    return scored
