"""State-only verification. Neither model text nor the language judge can grant credit."""
from dataclasses import replace
from types import SimpleNamespace

from bench_env.runner.base import Evaluator
from parl.uitars_gigpo.state_gt import CRASH

KEY = "os_recents_closed_app"


def marker(obs):
    prefs = obs.state["os"]["preferences"]
    return [KEY in prefs, prefs.get(KEY)]


def remove_injected_write(initial, final, perturb):
    """Undo exactly the witnessed crash write on a copy. Exit/home are agent choices."""
    if perturb.kind != CRASH or not perturb.trace:
        return final
    app = perturb.trace["origin"].get("app")
    events = [e for e in perturb.trace["events"] if e["event"] == "crash"]
    if not app or len(events) != 1:
        return final
    e = events[0]
    if (e["action"] != "CLICK" or e["button"] != "Close app" or e["active_app"] is not None
            or e.get("marker_before") != marker(initial)
            or e.get("marker_after") != [True, app] or marker(final) != [True, app]
            or marker(initial) == marker(final)):
        return final
    os_state = final.state["os"]
    prefs = dict(os_state["preferences"])
    existed, value = marker(initial)
    if existed:
        prefs[KEY] = value
    else:
        del prefs[KEY]
    return replace(final, state={**final.state, "os": {**os_state, "preferences": prefs}})


def _new_checks(issues, baseline):
    """Compare like-for-like checks. Reject ambiguous names or changed targets."""
    if not baseline or baseline.judge_error or baseline.success:
        return []
    previous = [i for i in baseline.issues if i.get("field")]
    prior = {i["field"]: i for i in previous}
    if len(previous) != len(prior):
        return []
    return [i for i in issues if i["field"] in prior and prior[i["field"]].get("passed") is False
            and i.get("expected") == prior[i["field"]].get("expected")]


def advanced_goal(result, prior):
    """Submitting an already-correct sheet is not new post-recovery work."""
    if prior.judge_error or prior.success:
        return False
    issues = [i for i in result.issues if i.get("field") and i["field"] != "answer_sheet.submitted"]
    if not issues:
        return bool(result.success and not result.issues)
    if len({i["field"] for i in issues}) != len(issues):
        return False
    return any(i.get("passed") is True and i.get("actual") not in (None, "", [], {})
               for i in _new_checks(issues, prior))


def partial_checks(result, baseline, sheet, *, v2=False):
    """Count distinct new goal checks, never mere submission or pre-existing facts."""
    if not result.clean or result.success:
        return 0, 0
    issues = [i for i in result.issues if i.get("field") and i["field"] != "answer_sheet.submitted"]
    if len(issues) < 2 or len({i["field"] for i in issues}) != len(issues):
        return 0, 0
    if sheet is not None:
        if sheet.get("submitted") is not True or not all(i["field"].startswith("answer_sheet.") for i in issues):
            return 0, 0
    if v2:
        issues = _new_checks(issues, baseline)
    elif sheet is None:
        if not baseline or baseline.judge_error or baseline.success:
            return 0, 0
        prior = {i.get("field"): i for i in baseline.issues}
        issues = [i for i in issues if i["field"] in prior and prior[i["field"]].get("passed") is False
                  and i.get("expected") == prior[i["field"]].get("expected")]
    hits = sum(i.get("passed") is True and i.get("actual") not in (None, "", [], {}) for i in issues)
    return (hits, len(issues)) if 0 < hits < len(issues) else (0, 0)


async def evaluate(task, initial, final, answer, perturb, stop, recovery_obs=None, *, v2=False):
    evaluator = Evaluator(judge_mode="state", eval_mode="grounded")

    async def check(obs, agent_answer):
        result = await evaluator.evaluate(task, initial, obs, SimpleNamespace(agent_answer=agent_answer))
        if result.judge_error:
            raise RuntimeError(f"{task.id} state judge failed: {result.judge_error}")
        return result

    raw = await check(final, answer)
    adjusted = final
    # A second evaluation may only remove the injected warning; never change task goals.
    if any(w["field"] == "os.preferences." + KEY for w in raw.warnings):
        adjusted = remove_injected_write(initial, final, perturb)
    result = raw if adjusted is final else await check(adjusted, answer)
    if result.success != raw.success or (result.passed and not raw.passed and len(raw.warnings) != 1):
        raise ValueError("Crash correction changed goal or unrelated side effects")
    partial = (0, 0)
    if stop == "COMPLETE" and result.clean and not result.success and len(result.issues) >= 2:
        sheet = None
        baseline = None
        if getattr(task, "answer_fields", None):
            sheet = adjusted.state["apps"].get("answer_sheet", {})
        if v2 or sheet is None:
            baseline = await evaluator.evaluate(task, initial, initial, SimpleNamespace(agent_answer=None))
        partial = partial_checks(result, baseline, sheet, v2=v2)
    advanced = False
    if recovery_obs is not None and stop == "COMPLETE" and result.clean and (result.success or partial[0]):
        prior = await evaluator.evaluate(task, initial, recovery_obs, SimpleNamespace(agent_answer=None))
        if v2:
            advanced = advanced_goal(result, prior)
        elif not prior.judge_error and not prior.success:
            if result.success:
                advanced = True
            else:
                # No award for submission alone or a field that was correct before returning.
                before = {i.get("field"): i for i in prior.issues}
                advanced = any(
                    i.get("passed") is True and i.get("field") != "answer_sheet.submitted"
                    and before.get(i.get("field"), {}).get("passed") is False
                    and before[i["field"]].get("expected") == i.get("expected")
                    for i in result.issues)
    return dict(goal=bool(result.success), clean=bool(result.clean), raw_clean=bool(raw.clean),
                advanced=advanced,
                corrected=adjusted is not final, hits=partial[0], checks=partial[1])
