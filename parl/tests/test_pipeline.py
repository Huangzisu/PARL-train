import copy
import json
from pathlib import Path
import tempfile
import unittest

from uitars_gigpo.advantages import (compute_batch_advantages, judge_group, perturbation_config,
                                    prepare_batch, validate_group)
from uitars_gigpo.bridge import initialize, open_batch, put_group, get_batch, mark_trained, transaction


def group(task, success=(False, True), thought=1, action=1):
    rolls = []
    for index, outcome in enumerate(success):
        s = dict(prompt_ids=[1], response_ids=[2, 3, 4], images=[],
                 token_roles=["thought", "action", "ignore"], old_log_probs=[-.2, -.4, -.6])
        rolls.append(dict(rollout_id=f"{task}-{index}", success=outcome,
                          steps=[dict(s, anchor={"thought": thought, "action": action}), dict(s)]))
    return dict(task_id=task, perturbation_type="pop", policy_version="base", rollouts=rolls)


class PipelineTest(unittest.TestCase):
    def test_training_host_supplies_task_and_judge_context(self):
        config = perturbation_config()
        tasks = [{"task_id": f"t{i}", "task_desc": f"Task {i}"} for i in range(config["tasks_per_type"])]
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "queue.db"
            first = config["perturbations_list"][0]
            info = initialize(db, tasks, perturbation_type=first)
            self.assertEqual(info["batches"], (len(tasks) + 31) // 32)
            meta = open_batch(db, "base")
            task = meta["task_ids"][0]
            payload = {"task_id": task, "rollouts": []}
            with transaction(db, write=True) as con:
                for i in range(meta["group_size"]):
                    cid = f"c{i}"
                    con.execute("INSERT INTO decisions VALUES(?,?,?,?,?,NULL)",
                                (cid, meta["batch_id"], "base", "Thought: interrupted.\nAction: back()", b"{}"))
                    payload["rollouts"].append(dict(rollout_id=f"r{i}", anchor=1, reward=i%2, completion_ids=[cid]))
            put_group(db, meta["batch_id"], payload)
            with transaction(db) as con:
                saved = json.loads(con.execute("SELECT payload FROM groups_data").fetchone()[0])
            self.assertEqual(saved["task_desc"], f"Task {task[1:]}")
            self.assertEqual(saved["perturbation_type"], first)
            self.assertEqual(saved["policy_version"], "base")

    def test_judge_uses_button_effects_for_each_type(self):
        config = perturbation_config()
        for kind in config["perturbations_list"]:
            calls = []
            def judge(prompt, data):
                calls.append((prompt, data))
                if "anchor_thought" in data:
                    return {"thought": 1}
                if "following_steps" in data:
                    return {"action": -1}
                return {"recovery": None}

            rollout = dict(anchor=1, reward=1, perturbation_gt="untrusted", perturbation_type="other",
                           steps=["Thought: Interrupted.\nAction: back()", "Thought: Retry.\nAction: back()"])
            result = judge_group(dict(task_desc="Test task", perturbation_type=kind, rollouts=[rollout]),
                                 group_size=1, judge=judge)
            self.assertEqual(result["rollouts"][0]["anchor_scores"], {"thought": 1, "action": -1})
            self.assertEqual(len(calls), 3)
            for prompt, data in calls:
                self.assertEqual(data["perturbation_type"], kind)
                self.assertEqual(data["task_desc"], "Test task")
                self.assertNotIn("perturbation_gt", data)
                self.assertNotIn("untrusted", prompt)
                for button in config["types"][kind]["buttons"]:
                    self.assertIn(button, prompt)

    def test_cross_task_standardization_and_recovery_scope(self):
        first = group("a", thought=1, action=-1)
        second = group("b", success=(True, True), thought=-1, action=1)
        for rollout in first["rollouts"]:
            rollout["steps"][1]["recovery"] = {
                "disturbed": True, "semantic_match": True, "next_state_recovered": True, "source_step": 0}
        rows, stats = prepare_batch([first, second], group_size=2, expected_tasks=2)
        unit = 1 / (1 + 1e-6)
        episode = -.5 / (.5 + 1e-6)
        self.assertEqual(rows[0]["loss_mask"], [1, 1, 0])
        self.assertAlmostEqual(rows[0]["advantages"][0], 1.0 * episode + 2.0 * unit)
        self.assertAlmostEqual(rows[0]["advantages"][1], 1.0 * episode - 2.0 * unit)
        self.assertEqual(rows[0]["advantages"][2], 0.)
        self.assertAlmostEqual(rows[1]["advantages"][0], 1.0 * episode + 1.125)
        self.assertEqual(rows[1]["advantages"][1], rows[1]["advantages"][0])
        self.assertAlmostEqual(rows[3]["advantages"][0], -1.0 * episode + 1.125)
        self.assertEqual(rows[3]["advantages"][1], rows[3]["advantages"][0])
        self.assertEqual(rows[5]["advantages"], [0., 0., 0.])
        self.assertEqual(stats["recovery_steps"], 2)

    def test_shared_anchor_normalizes_combined_raw_rewards_within_each_type(self):
        # Two tasks in pop have opposite Thought scores. Only one task has split Actions.
        a = group("a", thought=1, action=-1)
        b = group("b", thought=-1, action=1)
        b["rollouts"][0]["steps"][0]["anchor"]["action"] = -1
        other = dict(group("c"), perturbation_type="other")
        a["rollouts"][0]["steps"][1]["recovery"] = dict(
            disturbed=True, semantic_match=True, next_state_recovered=True)
        groups = [a, b, other]
        baseline, stats = prepare_batch(groups, group_size=2, expected_tasks=3)
        rows, shared_stats = prepare_batch(groups, group_size=2, expected_tasks=3, shared_anchor=True)
        self.assertEqual(stats["training_tokens"], shared_stats["training_tokens"])
        self.assertEqual(shared_stats["scored_anchor_steps"]["pert"], 6)
        self.assertEqual(rows[1::2], baseline[1::2])
        ae = -.5 / (.5 + 1e-6)
        # pop scores are +0.4, +0.4, -1, -0.4. The two 'other' scores are both +1.
        mean = -.15
        std = ((.55 ** 2 * 2 + .85 ** 2 + .25 ** 2) / 4) ** .5
        moments = shared_stats["anchor_moments_by_type"]["pop"]["pert"]
        self.assertAlmostEqual(moments["mean"], mean)
        self.assertAlmostEqual(moments["std"], std)
        expected = 1.0 * ae + 2.0 * (.4 - mean) / (std + 1e-6)
        self.assertEqual(rows[0]["loss_mask"], [1, 1, 0])
        self.assertAlmostEqual(rows[0]["advantages"][0], expected)
        self.assertEqual(rows[0]["advantages"], [rows[0]["advantages"][0]] * 2 + [0.])
        self.assertAlmostEqual(rows[1]["advantages"][1], 1.0 * ae + 1.125)
        self.assertEqual(rows[8]["advantages"], [1.0 * ae, 1.0 * ae, 0.])

    def test_shared_anchor_partial_scores_enter_moments_at_fixed_weights(self):
        labels = [(1, None), (-1, 1), (None, -1), (None, None)]
        rolls = [dict(reward=i % 2, anchor=2, steps=["a", "b", "c"],
                      anchor_scores=dict(thought=t, action=a), recovery=None)
                 for i, (t, a) in enumerate(labels)]
        scored = compute_batch_advantages([{"rollouts": rolls}], expected_tasks=1, group_size=4,
                                          shared_anchor=True)
        std = ((.7 ** 2 + .4 ** 2 + .3 ** 2) / 3) ** .5
        self.assertEqual(scored["scored_anchor_steps"], {"thought": 2, "action": 2, "pert": 3})
        self.assertAlmostEqual(scored["anchor_moments"]["pert"]["mean"], 0.)
        self.assertAlmostEqual(scored["anchor_moments"]["pert"]["std"], std)
        for r, signal in zip(scored["groups"][0]["rollouts"], [.7, -.4, -.3, None], strict=True):
            before, anchor, after = r["step_advantages"]
            ae = r["A_E"]
            self.assertEqual(before["A_total"], {"thought": 1.0 * ae, "action": 1.0 * ae})
            self.assertEqual(before["A_total"], after["A_total"])
            self.assertNotIn("A_pert", before)
            if signal is None:
                self.assertNotIn("A_pert", anchor)
                self.assertEqual(anchor["A_total"], before["A_total"])
            else:
                self.assertAlmostEqual(anchor["R_pert"], signal)
                self.assertAlmostEqual(anchor["A_pert"], signal / (std + 1e-6))
                self.assertEqual(r["A_S"], dict.fromkeys(("thought", "action"), anchor["A_pert"]))
                for value in anchor["A_total"].values():
                    self.assertAlmostEqual(value, 1.0 * ae + 2.0 * anchor["A_pert"])

    def test_shared_anchor_uniform_and_empty_groups_are_exact_zero(self):
        for label in (1, None):
            rolls = [dict(reward=0, anchor=1, steps=["a"], anchor_scores=dict(thought=label, action=None),
                          recovery=None) for _ in range(3)]
            scored = compute_batch_advantages([{"rollouts": rolls}], expected_tasks=1, group_size=3,
                                              shared_anchor=True)
            self.assertEqual(scored["scored_anchor_steps"]["pert"], 3 if label else 0)
            self.assertEqual(scored["anchor_moments"]["pert"]["std"], 0.)
            for r in scored["groups"][0]["rollouts"]:
                self.assertEqual(r["step_advantages"][0]["A_total"], {"thought": 0., "action": 0.})

    def test_recovery_bonus_is_independent_of_final_reward(self):
        rolls = [dict(reward=r, anchor=1, steps=["a", "b", "c"], anchor_scores={"thought": 1, "action": -1},
                      recovery={"source_step": 1, "recovery_step": 2, "confirmed_step": 3}) for r in (0, 1)]
        scored = compute_batch_advantages([{"rollouts": rolls}], expected_tasks=1, group_size=2)
        self.assertEqual(scored["recovery_candidates"], 2)
        self.assertEqual(len(scored["recovery_segments"]), 2)
        for r in scored["groups"][0]["rollouts"]:
            steps = r["step_advantages"]
            self.assertEqual([s["R_rec"] for s in steps], [0, .75, 0])
            self.assertAlmostEqual(steps[1]["A_total"]["thought"], 1.0 * r["A_E"] + 1.125)
            self.assertEqual(steps[1]["A_total"]["action"], steps[1]["A_total"]["thought"])
            self.assertEqual(steps[2]["A_total"], dict.fromkeys(("thought", "action"), 1.0 * r["A_E"]))

    def test_recovery_rewards_both_roles_when_all_rollouts_fail(self):
        g = group("a", success=(False, False), action=-1)
        steps = g["rollouts"][0]["steps"]
        steps[1]["recovery"] = dict(disturbed=True, semantic_match=True, next_state_recovered=True, source_step=0)
        steps.append(copy.deepcopy(steps[1]))
        rows, stats = prepare_batch([g], group_size=2, expected_tasks=1)
        self.assertEqual(stats["recovery_steps"], 1)
        self.assertEqual(rows[1]["loss_mask"], [1, 1, 0])
        self.assertAlmostEqual(rows[1]["advantages"][0], 1.125)
        self.assertAlmostEqual(rows[1]["advantages"][1], 1.125)
        self.assertEqual(rows[1]["advantages"][2], 0.)
        self.assertEqual(rows[2]["advantages"], [0., 0., 0.])

    def test_recovery_advantage_can_still_be_negative(self):
        rolls = [dict(reward=int(i > 0), anchor=1, steps=["a", "b", "c"],
                      anchor_scores={"thought": 1, "action": -1}, recovery=None) for i in range(8)]
        rolls[0]["recovery"] = dict(source_step=1, recovery_step=2, confirmed_step=3)
        scored = compute_batch_advantages([{"rollouts": rolls}], expected_tasks=1)
        r = scored["groups"][0]["rollouts"][0]
        recovery = r["step_advantages"][1]["A_total"]
        self.assertLess(recovery["action"], 0.)
        self.assertAlmostEqual(recovery["action"], 1.0 * r["A_E"] + 1.125)
        self.assertEqual(recovery["action"], recovery["thought"])

    def test_uniform_episode_weight_includes_missing_scores_and_ordinary_steps(self):
        rolls = [
            dict(reward=0, anchor=2, steps=["a", "b"], anchor_scores={"thought": 1, "action": None}, recovery=None),
            dict(reward=1, anchor=2, steps=["a", "b"], anchor_scores={"thought": None, "action": -1}, recovery=None),
        ]
        for weight in (.4, 1.):
            scored = compute_batch_advantages([{"rollouts": rolls}], expected_tasks=1, group_size=2,
                                               local_episode_weight=weight)
            for r in scored["groups"][0]["rollouts"]:
                ordinary, anchor = r["step_advantages"]
                self.assertEqual(anchor["A_S"], {"thought": 0., "action": 0.})
                self.assertEqual((ordinary["loss_group"], anchor["loss_group"]), ("normal", "anchor"))
                for role in r["anchor_scores"]:
                    expected = weight * r["A_E"]
                    self.assertEqual(ordinary["A_total"][role], expected)
                    self.assertAlmostEqual(anchor["A_total"][role], expected)

    def test_invalid_logprobs_and_zero_variance(self):
        g = group("a", success=(False, False))
        rows, _ = prepare_batch([g], group_size=2, expected_tasks=1)
        self.assertTrue(all(max(map(abs, r["advantages"])) == 0. for r in rows))
        g["rollouts"][0]["steps"][0]["old_log_probs"] = [-1.]
        with self.assertRaises(ValueError):
            validate_group(g, 2)

    def test_mixed_anchor_statistics_are_per_type_and_role(self):
        a = group("a", success=(False, False), thought=1, action=1)
        b = dict(group("b", success=(False, False), thought=-1, action=1), perturbation_type="other")
        c = group("c", success=(False, False), thought=-1, action=1)
        b["rollouts"][0]["steps"][0]["anchor"]["action"] = -1
        rows, stats = prepare_batch([a, b, c], group_size=2, expected_tasks=3)
        unit = 2.0 / (1 + 1e-6)
        self.assertEqual(rows[0]["advantages"], [unit, 0., 0.])
        self.assertEqual(rows[4]["advantages"], [0., -unit, 0.])
        self.assertEqual(rows[6]["advantages"], [0., unit, 0.])
        self.assertEqual(rows[8]["advantages"], [-unit, 0., 0.])
        self.assertEqual(stats["anchor_steps"], 6)
        self.assertEqual(stats["anchor_moments_by_type"]["other"]["thought"]["std"], 0.)
        self.assertEqual(stats["anchor_moments_by_type"]["pop"]["action"]["std"], 0.)
        with self.assertRaisesRegex(ValueError, "policy_version"):
            prepare_batch([a, dict(b, policy_version="stale")], group_size=2, expected_tasks=2)

    def test_replay_and_no_replacement_tail(self):
        catalog = {"pop": [str(i) for i in range(500)], "other": ["t"]}
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "queue.db"
            initialize(db, catalog, group_size=2)
            policy = "base"
            visited = set()
            for i in range(16):
                batch = open_batch(db, policy)
                uid = batch["batch_id"]
                self.assertEqual(batch["perturbation_type"], "pop")
                self.assertEqual(len(batch["task_ids"]), 20 if i == 15 else 32)
                self.assertFalse(visited.intersection(batch["task_ids"]))
                visited.update(batch["task_ids"])
                with self.assertRaises(ValueError):
                    get_batch(db, uid)
                for t in batch["task_ids"]:
                    g = dict(group(t), policy_version=policy)
                    self.assertFalse(put_group(db, uid, g)["duplicate"])
                self.assertTrue(put_group(db, uid, g)["duplicate"])
                bad = copy.deepcopy(g)
                bad["rollouts"][0]["success"] = True
                with self.assertRaises(ValueError):
                    put_group(db, uid, bad)
                self.assertEqual(get_batch(db, uid)[0]["status"], "ready")
                version = "policy-" + uid
                mark_trained(db, uid, version)
                mark_trained(db, uid, version)
                with self.assertRaises(ValueError):
                    open_batch(db, policy)
                policy = version
            self.assertEqual(len(visited), 500)
            self.assertEqual(open_batch(db, policy)["perturbation_type"], "other")


if __name__ == "__main__":
    unittest.main()
