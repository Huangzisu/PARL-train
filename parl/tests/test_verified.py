"""End-to-end state credit tests without a language service or GPU."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from uitars_gigpo import bridge
from uitars_gigpo.advantages import compute_batch_advantages
from uitars_gigpo.state_gt import manifest
from uitars_gigpo.verified import apply_verified, ANCHOR_CAP, RECOVERY_CAP


def rollout(index, *, win=False, thought=1, hit=False, progress=False):
    route = dict(app="clock", path="/")
    def event(step, before, after, name, button, action):
        return dict(step=step, before=before, after=after, event=name, button=button,
                    route=route, action=action, active_app="clock")
    events = ([event(2, "dialog", "closed", "dismiss", "Back", "BACK"),
               event(3, "closed", "closed", "outside", None, "CLICK")] if hit else [
               event(2, "dialog", "dialog", "miss", None, "CLICK"),
               event(3, "dialog", "closed", "dismiss", "Close ad", "CLICK")])
    events.append(event(4, "closed", "closed", "outside", None, "COMPLETE"))
    return dict(rollout_id=f"r{index:02d}", reward=int(win), passed=win, stop_reason="COMPLETE",
                steps=["x"]*4, completion_ids=list("abcd"), anchor=2, invalid_steps=[],
                intervention=dict(origin=route, events=events), recovery=None,
                anchor_scores=dict(thought=thought, action=1 if hit else -1),
                verdict=dict(goal=win, clean=True, raw_clean=True, corrected=False, advanced=win or progress,
                             hits=int(progress), checks=2 if progress else 0))


def score(rolls, kind="ad_popup", version="verified_v1"):
    group = dict(task_id="example", policy_version="base", perturbation_type="ad_popup", rollouts=rolls)
    group["perturbation_type"] = kind
    return apply_verified(compute_batch_advantages([group], expected_tasks=1, shared_anchor=True), version=version)


def panel(index, *, win=False, miss=False, button="Check Wi-Fi"):
    r = rollout(index, win=win)
    events = r["intervention"]["events"]
    events[0].update(event="open", after="panel", button=button)
    events[1].update(before="panel", event="return", button="Back")
    if miss:
        events.insert(1, dict(events[1], event="miss", button=None, after="panel"))
        events[2]["step"], events[3]["step"] = 4, 5
        r["steps"].append("x")
        r["completion_ids"].append("e")
    return r


class CreditTest(unittest.TestCase):
    def test_verified_publish_and_retry_use_policy_id(self):
        from uitars_gigpo import train
        with tempfile.TemporaryDirectory() as root:
            db = Path(root) / "queue.sqlite3"
            db.touch()
            args = train.parse_args(["--db", str(db), "--batch-id", "b00001", "--shared-anchor",
                                     "--nokl", "--output-root", root])
            meta = dict(batch_id="b00001", task_ids=["t"], policy_version="base", status="ready",
                        reward_mode="verified", credit_version="verified_v2", credit_v2_from=1,
                        schedule="split", input_fingerprint="test", perturbation_type="ad_popup")
            group = dict(task_id="t", policy_version="base", perturbation_type="ad_popup",
                         rollouts=[{"completion_ids": ["one"]}])
            actor = Mock()
            actor.train_one_batch.return_value = {"optimizer_steps": 1}
            with (patch.dict("sys.modules", {"uitars_gigpo.actor": actor}),
                  patch.object(train, "get_batch", return_value=(meta, [group])),
                  patch.object(train, "prepare_recorded", return_value=([], dict(decision_steps=0, training_tokens=0))),
                  patch.object(train, "mark_trained") as publish):
                result = train.run(args)
                self.assertEqual(result["spec"]["advantage_mode"], "verified_v2")
                self.assertEqual(train.run(args), result)
                actor.train_one_batch.assert_called_once()
                self.assertTrue(actor.train_one_batch.call_args.kwargs["output_dir"].name.startswith(".policy-b00001-"))
                self.assertEqual(publish.call_count, 2)
                for call in publish.call_args_list:
                    self.assertEqual(call.args, (db, "b00001", "policy-b00001"))

    def test_switch_requires_a_closed_batch_and_survives_resume(self):
        with tempfile.TemporaryDirectory() as root:
            db = Path(root)/"queue.sqlite3"
            tasks = list(manifest().values())
            bridge.initialize(db, tasks, schedule="split", reward_mode="verified")
            with bridge.transaction(db, write=True) as con:
                con.execute("DROP TABLE mobilegym_split")
                con.execute("CREATE TABLE mobilegym_split(schema_version INTEGER)")
                con.execute("INSERT INTO mobilegym_split VALUES(3)")
            bridge.open_batch(db, "base")
            with self.assertRaisesRegex(ValueError, "unopened"):
                bridge.enable_credit_v2(db)
            with bridge.transaction(db, write=True) as con:
                con.execute("UPDATE batches SET published='policy-b00001' WHERE idx=1")
            self.assertEqual(bridge.enable_credit_v2(db), 2)
            bridge.initialize(db, tasks, schedule="split", reward_mode="verified")
            self.assertNotIn("credit_version", bridge.current(db))
            next_batch = bridge.open_batch(db, "policy-b00001")
            self.assertEqual(next_batch["credit_version"], "verified_v2")
            self.assertEqual(next_batch["credit_v2_from"], 2)
            with self.assertRaises(ValueError):
                bridge.enable_credit_v2(db)

    def test_successful_path_keeps_episode_credit_but_not_for_miss(self):
        rolls = [panel(i, win=i <= 2, miss=i == 2) for i in range(1, 9)]
        old = score(rolls, "wifi_check_forced")
        new = score(rolls, "wifi_check_forced", "verified_v2")
        self.assertEqual(values(old)[1], 0)
        for i in (0, 1):
            a = values(new, i)
            self.assertGreater(a[1], 0)
            self.assertAlmostEqual(a[1], a[0])
            self.assertAlmostEqual(a[2+i], a[0] + RECOVERY_CAP)
        self.assertEqual(values(new, 1)[2], 0)
        self.assertLess(values(new, 2)[0], 0)
        self.assertEqual(values(new, 2)[1:3], [0, 0])
        self.assertEqual(new["verified"]["panel_positive"], 2)
        self.assertEqual(new["verified"]["corrected_success"], old["verified"]["corrected_success"])

    def test_detour_timeout_and_unconfirmed_open_are_not_rewarded(self):
        rolls = [panel(i, win=i <= 3, button="Update now") for i in range(1, 9)]
        rolls[0]["intervention"]["events"][1].update(event="auto", button=None)
        rolls[1]["intervention"]["events"][1].update(active_app="other")
        for r in rolls[2:]:
            r["intervention"]["events"][1].update(button="Cancel")
        new = score(rolls, "app_update_double", "verified_v2")
        self.assertEqual(values(new)[1:3], [0, 0])
        self.assertEqual(values(new, 1)[1:3], [0, 0])
        self.assertEqual(values(new, 2)[1], 0)
        self.assertGreater(values(new, 2)[2], 0)
        self.assertFalse(new["recovery_segments"])

    def test_dismiss_only_is_not_task_progress(self):
        rolls = [rollout(i, hit=True, progress=i==1) for i in range(1, 9)]
        new = score(rolls, version="verified_v2")
        self.assertEqual([values(new, i)[1] for i in range(8)], [0]*8)
        self.assertGreater(values(new)[0], 0)
        self.assertEqual(values(new)[-1], 0)
        self.assertEqual(new["verified"]["anchor_without_progress_positive"], 0)

    def test_crash_requires_reentry_for_setup_credit(self):
        rolls = [rollout(i, win=i <= 2, hit=True) for i in range(1, 9)]
        for r in rolls:
            events = r["intervention"]["events"]
            events[0].update(event="crash", action="CLICK", button="Close app", active_app=None, route={})
        rolls[1]["intervention"]["events"][1].update(active_app="other")
        new = score(rolls, "app_crash_forced", "verified_v2")
        self.assertEqual(values(new)[1], values(new)[0])
        self.assertEqual(values(new, 1)[1], 0)
        self.assertEqual(len(new["recovery_segments"]), 1)
        self.assertEqual(new["verified"]["local_mean"], 0)


def values(scored, i=0):
    return [s["A_total"]["action"] for s in scored["groups"][0]["rollouts"][i]["step_advantages"]]


class VerifiedTest(unittest.TestCase):
    def test_queue_cannot_switch_reward_either_way(self):
        with tempfile.TemporaryDirectory() as root:
            for old, new in [("legacy", "verified"), ("verified", "legacy")]:
                db = Path(root) / old
                tasks = list(manifest().values())
                bridge.initialize(db, tasks, schedule="split", reward_mode=old)
                self.assertEqual(bridge.open_batch(db, "base")["reward_mode"], old)
                with self.assertRaisesRegex(ValueError, "Reward mode"):
                    bridge.initialize(db, tasks, schedule="split", reward_mode=new)

    def test_thought_never_overrides_action_and_recovery_is_local(self):
        rolls = [rollout(i, win=i == 1, hit=i == 3) for i in range(1, 9)]
        base = score(rolls)
        for r in rolls:
            r["anchor_scores"]["thought"] = -1
        flipped = score(rolls)
        for i in range(8):
            self.assertEqual(values(base, i), values(flipped, i))
        first = values(base)
        self.assertEqual(first[1], 0)
        self.assertAlmostEqual(first[2]-first[0], RECOVERY_CAP)
        self.assertEqual(len(base["recovery_segments"]), 1)
        self.assertLess(values(base, 1)[1], 0)
        self.assertLess(values(base, 2)[1], 0)  # 1/8 wins: local reward cannot flip a loss
        self.assertAlmostEqual(values(base, 2)[1]-values(base, 2)[0], ANCHOR_CAP)

    def test_sparse_signals_cannot_reward_false_completion_or_noops(self):
        rolls = [rollout(i, progress=i == 1) for i in range(1, 9)]
        result = score(rolls)
        self.assertGreater(values(result)[0], 0)
        self.assertLess(values(result)[1], 0)
        self.assertEqual(values(result)[-1], 0)
        self.assertLess(values(result, 1)[0], 0)
        rolls[0]["invalid_steps"] = [1]
        self.assertEqual(values(score(rolls))[0], 0)
        rolls[0]["verdict"]["clean"] = False
        with self.assertRaises(ValueError):
            score(rolls)

    def test_no_forged_correction_or_recovery(self):
        rolls = [rollout(i, win=i == 1) for i in range(1, 9)]
        rolls[0]["verdict"]["advanced"] = False
        self.assertEqual(score(rolls)["recovery_segments"], [])
        rolls[0]["verdict"]["advanced"] = True
        rolls[0]["intervention"]["events"][1]["active_app"] = "other"
        self.assertEqual(score(rolls)["recovery_segments"], [])
        rolls[0]["verdict"].update(corrected=True, raw_clean=False)
        with self.assertRaisesRegex(ValueError, "unverified crash"):
            score(rolls)
