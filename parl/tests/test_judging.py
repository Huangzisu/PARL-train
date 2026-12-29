"""Judge output handling and whole-batch anchor statistics, with no network calls."""

import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from uitars_gigpo import advantages as adv
from uitars_gigpo import bridge, train


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.rollout = dict(rollout_id="r01", reward=1, anchor=1, completion_ids=["a", "b", "c"],
                            steps=["Thought: Close ad.\nAction: click(1,2)",
                                   "Thought: Wrong page, go back.\nAction: back()",
                                   "Thought: Continue.\nAction: click(3,4)"])
        self.group = dict(task_id="task", task_desc="Set a timer.", perturbation_type="ad_popup",
                          rollouts=[self.rollout])

    def test_32_workers_order_and_partial_cache_resume(self):
        groups = [dict(self.group, task_id=str(i), rollouts=[
            dict(self.rollout, rollout_id=f"r{j}") for j in range(8)]) for i in range(5)]
        profile = train.judge_profile("last")
        gate = threading.Barrier(32, timeout=10)

        def worker(group, index, *, screens_by_id, checkpoint, stop):
            # The first group is cached. All remaining rollouts must fit at once.
            self.assertNotEqual(group["task_id"], "0")
            self.assertTrue(callable(checkpoint))
            self.assertFalse(stop.is_set())
            gate.wait()
            return dict(group["rollouts"][index], evidence=f"{group['task_id']}/{index}")

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "queue.sqlite3"
            bridge.initialize(db, {"ad_popup": [g["task_id"] for g in groups]})
            bridge.store_judgment(db, "b00001", dict(groups[0]), profile=profile)
            with patch.object(train, "judge_rollout", side_effect=worker) as run:
                judged = train.judge_groups(db, "b00001", groups, {}, profile)
                self.assertEqual(run.call_count, 32)
            for i, g in enumerate(judged[1:], 1):
                self.assertEqual([r["evidence"] for r in g["rollouts"]], [f"{i}/{j}" for j in range(8)])
            with patch.object(train, "judge_rollout") as repeat:
                self.assertEqual(train.judge_groups(db, "b00001", groups, {}, profile), judged)
                repeat.assert_not_called()

    def test_failed_rollout_does_not_cache_incomplete_group(self):
        group = dict(self.group, rollouts=[self.rollout, dict(self.rollout, rollout_id="r02")])
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                train, "judge_rollout", side_effect=RuntimeError("judge unavailable")):
            db = Path(tmp) / "queue.sqlite3"
            bridge.initialize(db, {"ad_popup": ["task"]})
            with self.assertRaisesRegex(RuntimeError, "judge unavailable"):
                train.judge_groups(db, "b00001", [group], None, None)
            self.assertIsNone(bridge.load_judgment(db, "b00001", group))

    def test_sdk_null_and_invalid_json_repeat_only_one_channel_at_a_time(self):
        client = Mock()
        create = client.chat.completions.create
        replies = [None, '{"thought":null}', '{"thought":1}',
                   'null', '{"action":null}', '{"action":-1}',
                   'null', '{bad json', '{"recovery":null}']
        create.side_effect = [SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=reply))]) for reply in replies]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(adv, "_judge_client", return_value=(client, "mock")), \
                self.assertLogs(adv.logger, level="WARNING") as logs:
            paths = {cid: Path(tmp) / (cid + ".png") for cid in self.rollout["completion_ids"]}
            for cid, path in paths.items():
                path.write_bytes(cid.encode())
            result = adv.judge_group(self.group, screens_by_id=paths, group_size=1)["rollouts"][0]
        self.assertEqual(result["anchor_scores"], {"thought": 1, "action": -1})
        self.assertIsNone(result["recovery"])
        self.assertEqual(len(logs.output), 6)
        self.assertEqual(create.call_count, 9)
        for i, expected in enumerate([1, 2, 3]):
            calls = create.call_args_list[3*i:3*i+3]
            messages = [call.kwargs["messages"] for call in calls]
            content = messages[0][1]["content"]
            self.assertEqual(sum(part["type"] == "image_url" for part in content), expected)
            self.assertNotIn("reward", json.loads(content[0]["text"]))
            for n in (1, 2):
                self.assertEqual(messages[n][1]["content"], content)
                self.assertIn(f"第 {n+1} 次评判", messages[n][0]["content"])

    def test_failed_rollout_with_no_confirmed_recovery_earns_no_bonus(self):
        self.rollout["reward"] = 0
        judge = Mock(side_effect=[{"thought": -1}, {"action": -1}, {"recovery": None}])
        judged = adv.judge_group(self.group, judge=judge, group_size=1)
        self.assertEqual(judge.call_count, 3)
        self.assertEqual(judge.call_args.args[1]["steps"], self.rollout["steps"])
        result = adv.compute_batch_advantages([judged], expected_tasks=1, group_size=1)
        self.assertEqual(result["recovery_candidates"], 1)
        self.assertEqual(result["recovery_segments"], [])
        for step in result["groups"][0]["rollouts"][0]["step_advantages"]:
            self.assertEqual(step["R_rec"], 0)

    def test_missing_recovery_action_requires_recheck(self):
        self.rollout["steps"][1] = "Thought: Return to the timer.\nAction: "
        judge = Mock(side_effect=[{"thought": 1}, {"action": -1},
                                  {"recovery": {"source_step": 1, "recovery_step": 2, "confirmed_step": 3}},
                                  {"recovery": None}])
        with self.assertLogs(adv.logger, level="WARNING"):
            result = adv.judge_group(self.group, judge=judge, group_size=1)["rollouts"][0]
        self.assertEqual(judge.call_count, 4)
        self.assertIn("缺少有效 Action", judge.call_args.args[0])
        self.assertIsNone(result["recovery"])

    def test_bounded_invalid_replies_and_no_retry_for_config_errors(self):
        for reply in [None, {}, {"thought": 0}, {"thought": True}, {"thought": "1"}]:
            judge = Mock(return_value=reply)
            with self.assertLogs(adv.logger, level="WARNING"), self.assertRaises(adv.JudgeOutputError):
                adv.judge_group(self.group, group_size=1, judge=judge)
            self.assertEqual(judge.call_count, 3)
        judge = Mock(side_effect=RuntimeError("missing credentials"))
        with self.assertRaisesRegex(RuntimeError, "credentials"):
            adv.judge_group(self.group, group_size=1, judge=judge)
        self.assertEqual(judge.call_count, 1)

    def test_batch_anchor_population_includes_repeated_ids_across_all_32_tasks(self):
        groups = []
        for i in range(32):
            # Constant scores within each task distinguish whole-batch from per-task normalization.
            rolls = [dict(rollout_id=f"r{j:02}", reward=j % 2, anchor=2, steps=["a", "b", "c"],
                          anchor_scores={"thought": 1 if i < 16 else -1, "action": 1 if i < 8 else -1},
                          recovery=None) for j in range(8)]
            groups.append(dict(task_id=str(i), perturbation_type="ad_popup", policy_version="base", rollouts=rolls))
        result = adv.compute_batch_advantages(groups)
        self.assertEqual(result["scored_anchor_steps"], {"thought": 256, "action": 256})
        self.assertEqual(result["anchor_moments"]["thought"], {"mean": 0, "std": 1})
        self.assertEqual(result["anchor_moments"]["action"]["mean"], -.5)
        first = result["groups"][0]["rollouts"][0]
        self.assertAlmostEqual(first["A_S"]["action"], 1.5 / (.75 ** .5 + 1e-6))
        self.assertAlmostEqual(first["A_S"]["thought"], 1 / (1 + 1e-6))
        self.assertEqual(first["step_advantages"][0]["A_S"], {"thought": 0., "action": 0.})
        self.assertEqual(first["step_advantages"][1]["A_S"], first["A_S"])
        groups[0]["rollouts"][0]["anchor_scores"]["action"] = None
        groups[0]["rollouts"][1].update(anchor=None, anchor_scores={"thought": None, "action": None})
        result = adv.compute_batch_advantages(groups)
        self.assertEqual(result["scored_anchor_steps"], {"thought": 255, "action": 254})
        self.assertAlmostEqual(result["anchor_moments"]["action"]["mean"], (62 - 192) / 254)
        self.assertEqual(result["groups"][0]["rollouts"][0]["A_S"]["action"], 0.)
