"""Verified v2: assign credit to the actions that actually resolved an overlay."""
from dataclasses import dataclass

from .state_gt import CRASH


# These panels have no visible "dismiss" button. Android Back is also valid.
FORCED_PANELS = frozenset({
    "wifi_check_forced", "low_battery_forced", "youth_mode_forced", "location_permission_prompt",
})
BLOCKED = frozenset({"miss", "interact", "leave", "exit", "auto"})


@dataclass(frozen=True)
class Resolution:
    returned: int | None = None
    setup: int | None = None


def resolve(kind, trace):
    """Find a single witnessed return. Missing a tap does not poison the next tap."""
    origin = trace["origin"]
    app = origin.get("app")
    # An empty route can also mean a failed route lookup. Only accept a witnessed
    # launcher -> launcher transition, never an unobserved or unregistered app.
    if not app and (kind == CRASH or origin or trace.get("origin_active", False) is not None):
        return Resolution()
    if trace.get("origin_active", app) != app:
        return Resolution()
    opened = crashed = None
    for e in trace["events"]:
        event = e["event"]
        if event in ("exit", "leave", "auto", "interact"):
            return Resolution()
        if event == "miss":
            continue
        if event == "open":
            if kind in FORCED_PANELS and e["route"] == origin and e["active_app"] == app:
                opened = e["step"]
            continue
        if event == "crash":
            crashed = e["step"]
            continue
        same_screen = e["route"] == origin and e["active_app"] == app
        if kind == CRASH:
            if crashed and event == "outside" and same_screen and e["action"] in ("CLICK", "AWAKE", "BACK"):
                return Resolution(e["step"], crashed)
            # Do not attribute a later click on an already restored screen to recovery.
            if same_screen or e["action"] == "HOME":
                return Resolution()
        elif event in ("dismiss", "return") and same_screen:
            return Resolution(e["step"], opened if event == "return" else None)
        else:
            return Resolution()
    return Resolution()


def assign(roll, kind, progress, tie, stats, anchor_cap, recovery_cap):
    """Preserve episode evidence on a valid path; never pay just for taking a detour."""
    trace, anchor = roll["intervention"], roll["anchor"]
    resolution = resolve(kind, trace)
    returned, setup = resolution.returned, resolution.setup
    events = trace["events"]
    v, win = roll["verdict"], bool(roll["reward"])
    prompt = returned is not None and returned <= anchor + 2
    direct = returned == anchor
    advanced = v["clean"] and v["advanced"] and (win or progress > 0)
    recovery = (prompt and not direct and returned < len(roll["steps"]) and advanced)
    # Opening an optional panel is not a recovery strategy. Keep credit for
    # getting back, without an extra incentive to visit the panel first.
    if recovery and any(e["event"] == "open" for e in events) and setup is None:
        recovery = False
    blocked = set(roll["invalid_steps"])
    blocked.update(e["step"] for e in events if e["event"] in BLOCKED)
    if not win:
        blocked.add(len(roll["steps"]))
    # A missed return can be retried. Only the actual setup/return actions
    # qualify, never all the steps between them.
    valid = {t for t in (setup, returned) if t is not None} - blocked
    intervention = {e["step"] for e in events if e["before"] != "closed"}
    first = events[0]["event"]
    local = -anchor_cap if first in BLOCKED else anchor_cap if direct and win else 0.
    if first == "open" and kind in FORCED_PANELS:
        stats["panel_open"] += 1
        stats["panel_verified"] += int(setup == anchor)
        stats["panel_verified_wins"] += int(setup == anchor and win)
    stats["resolved"] += int(returned is not None)
    stats["multi_step"] += int(setup is not None)
    for step in roll["step_advantages"]:
        t = step["step"]
        bonus = recovery_cap if recovery and t == returned else 0.
        if t in valid:
            # A later failure is not evidence against an observed correct return.
            # Keep the group-relative terminal signal on successes. In a failed
            # group only verifiable progress can generate a positive signal.
            total = roll["A_E"] if win else 0.
            if t == anchor:
                total += local
            if bonus:
                total += bonus
        else:
            total = roll["A_E"] + (0. if t == anchor else tie)
            if t == anchor:
                total += local
            if t in intervention:
                # An unconfirmed or unnecessary panel is not itself a misclick.
                total = min(0., total) if t in blocked else 0.
        if t in blocked:
            total = min(0., total)
        if t == anchor:
            stats["wrong_positive"] += int(t not in valid and total > 0)
            stats["panel_positive"] += int(first == "open" and t == setup and total > 0)
            stats["anchor_positive"] += int(total > 0)
            stats["anchor_negative"] += int(total < 0)
            stats["anchor_without_progress_positive"] += int(not win and not progress and total > 0)
        stats["blocked_positive"] += int(t in blocked and total > 0)
        stats["resolved_negative"] += int(t in valid and total < 0)
        step["loss_group"] = "anchor" if t == anchor else "recovery" if bonus else "normal"
        step["R_rec"] = bonus
        step["A_total"] = dict.fromkeys(("thought", "action"), total)
    return local, returned if prompt else None, recovery
