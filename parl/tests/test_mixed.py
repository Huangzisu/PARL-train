"""Mixed assignments, recorded rollout replay and per-type credit, with no external requests."""

from collections import Counter
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib import request, error

from uitars_gigpo import advantages, bridge, train


class MixedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "queue.sqlite3"
        self.tasks = json.loads((bridge.PROJECT / "tasks_sub.json").read_text())
        self.types = advantages.perturbation_config()["perturbations_list"]
        self.plan = bridge.initialize(self.db, self.tasks)

    def test_no_collisions_and_exact_coverage(self):
        self.assertEqual(self.plan, dict(schedule="mixed", batches=20, task_conditions=1920, group_size=8))
        with bridge.transaction(self.db) as con:
            assignments = [json.loads(r[0]) for r in con.execute("SELECT tasks FROM batches ORDER BY idx")]
        pairs = Counter()
        for assignment in assignments:
            self.assertEqual(len(assignment), 96)
            self.assertEqual(Counter(assignment.values()), dict.fromkeys(self.types, 8))
            pairs.update(assignment.items())
        self.assertEqual(pairs, Counter((t["task_id"], k) for t in self.tasks for k in self.types))
        self.assertEqual(self.plan, bridge.initialize(self.db, self.tasks))
        with self.assertRaisesRegex(ValueError, "different plan"):
            bridge.initialize(self.db, self.tasks, seed=3)

    def test_http_retries_and_assignment(self):
        bridge.open_batch(self.db, "base")
        server = bridge.create_server(self.db, "127.0.0.1", 0, "unused", self.root)
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}/v1"
        client = request.build_opener(request.ProxyHandler({}))

        def call(path, body=None):
            with client.open(base + path, json.dumps(body).encode() if body else None, timeout=5) as response:
                return json.load(response)

        state = call("/batch")
        self.assertNotIn("perturbation_type", state)
        self.assertEqual(state["total_batches"], 20)
        self.assertEqual(len(state["missing_task_ids"]), 96)
        task, other = state["missing_task_ids"][:2]
        kind = state["perturbation_by_task"][task]
        self.assertNotEqual(kind, state["perturbation_by_task"][other])
        step = dict(prompt_ids=[1], response_ids=[2], token_roles=["action"], images=[], old_log_probs=[-.1])
        responses = [({"id": f"id{i}", "choices": [{"message": {"content": "Action: back()"}}]}, step)
                     for i in range(8)]
        with patch.object(bridge, "forward_chat", side_effect=responses):
            ids = [call("/chat/completions", {"model": "ui-tars-1.5-7b--base"})["id"] for _ in range(8)]
        body = dict(task_id=task, rollouts=[dict(rollout_id=str(i), reward=0, anchor=None, completion_ids=[cid])
                                           for i, cid in enumerate(ids)])
        endpoint = f'/batches/{state["batch_id"]}/groups'
        for invalid in [dict(perturbation_type=state["perturbation_by_task"][other]), dict(policy_version="stale")]:
            with self.assertRaises(error.HTTPError) as exc:
                call(endpoint, {**body, **invalid})
            self.assertEqual(exc.exception.code, 409)
        self.assertFalse(call(endpoint, body)["duplicate"])
        self.assertTrue(call(endpoint, dict(body, perturbation_type=kind, policy_version="base"))["duplicate"])
        with self.assertRaises(error.HTTPError) as exc:
            call(endpoint, dict(body, task_id=other))
        self.assertEqual(exc.exception.code, 409)
        self.assertEqual(bridge.initialize(self.db, self.tasks), self.plan)
        updated = call("/batch")
        self.assertEqual(updated["perturbation_by_task"], state["perturbation_by_task"])
        self.assertEqual(updated["received"], 1)
        self.assertNotIn(task, updated["missing_task_ids"])
        self.assertEqual(len(updated["missing_task_ids"]), 95)

    def test_one_mixed_update_from_recorded_ids(self):
        meta = bridge.open_batch(self.db, "base")
        screen = self.root / "screen.png"
        screen.write_bytes(b"mock screen")
        groups = []
        with bridge.transaction(self.db, write=True) as con:
            for task, kind in meta["perturbation_by_task"].items():
                rolls = []
                size = 2 + self.types.index(kind) % 3
                replay = dict(prompt_ids=[1], response_ids=[2] * size, images=[screen.name],
                              token_roles=["thought"] + ["action"] * (size - 1), old_log_probs=[-.1] * size)
                for i in range(8):
                    ids = [f"{task}-{i}-{j}" for j in range(2)]
                    rolls.append(dict(rollout_id=f"r{i}", anchor=1, reward=i % 2, completion_ids=ids))
                    con.executemany("INSERT INTO decisions VALUES(?,?,?,?,?,NULL)",
                                    [(cid, meta["batch_id"], "base", "Thought: close.\nAction: back()",
                                      json.dumps(replay).encode()) for cid in ids])
                groups.append(dict(task_id=task, rollouts=rolls))
        for group in reversed(groups):
            bridge.put_group(self.db, meta["batch_id"], group)
        self.assertEqual(bridge.current(self.db)["status"], "ready")

        def judge(prompt, payload, *, screenshots):
            kind = payload["perturbation_type"]
            self.assertIn(kind, prompt)
            self.assertEqual(screenshots[0], (1, str(screen.resolve())))
            if "anchor_thought" in payload:
                return {"thought": 1 if kind == self.types[0] else -1}
            self.assertEqual(screenshots[1], (2, str(screen.resolve())))
            return {"action": 1}

        args = SimpleNamespace(db=self.db, batch_id=meta["batch_id"], media_root=self.root, max_context=16384,
                               max_images=5, output_root=self.root / "checkpoints", base_model=train.BASE_MODEL,
                               lr=1e-5, omega=1.2, epsilon=1e-6, local_episode_weight=.4, alpha_rec=.75,
                               recovery_weight=.6, judge_images="last", prepare_only=True, world_size=2)
        actor = Mock()
        actor.train_one_batch.return_value = {"optimizer_steps": 1}
        def judge_rollout(*a, **kw):
            return advantages.judge_rollout(*a, judge=judge, **kw)

        with patch("sys.stderr", io.StringIO()), patch.object(train, "judge_rollout", judge_rollout):
            prepared = train.run(args)
        args.prepare_only = False
        with patch.dict("sys.modules", {"uitars_gigpo.actor": actor}), patch.object(train, "judge_rollout") as repeat:
            report = train.run(args)
            self.assertEqual(train.run(args), report)
            repeat.assert_not_called()
        actor.train_one_batch.assert_called_once()
        self.assertEqual(report["advantages"], prepared["advantages"])
        self.assertTrue(report["spec"]["use_kl_loss"])
        self.assertEqual(report["spec"]["kl_loss_coef"], .01)
        self.assertEqual(report["spec"]["episode_weight_scope"], "all_steps")
        self.assertEqual(report["spec"]["loss_group_weights"], {"normal": .90, "anchor": .09, "recovery": .01})
        stats = report["advantages"]
        self.assertEqual(stats["trajectories"], 768)
        self.assertEqual(stats["scored_anchor_steps"], {"thought": 768, "action": 768})
        for kind, item in stats["by_perturbation"].items():
            self.assertEqual((item["tasks"], item["trajectories"], item["success_rate"]), (8, 64, .5))
            self.assertEqual(item["training_tokens"], 128 * (2 + self.types.index(kind) % 3))
            self.assertEqual(stats["scored_anchor_steps_by_type"][kind], {"thought": 64, "action": 64})
            moments = stats["anchor_moments_by_type"][kind]["thought"]
            self.assertEqual(moments, dict(mean=1 if kind == self.types[0] else -1, std=0))
        for row in actor.train_one_batch.call_args.args[0]:
            kind = meta["perturbation_by_task"][row["task_id"]]
            self.assertEqual(row["perturbation_type"], kind)
            group = "normal" if row["step_index"] else "anchor"
            self.assertEqual(row["loss_group"], group)
            count = stats["by_perturbation"][kind]["training_tokens"] / 2
            # No recoveries in this fixture. The remaining shares must be 10/11 and 1/11.
            self.assertAlmostEqual(row["loss_denominator"], 12 * count * (1.1 if group == "normal" else 11))
            self.assertEqual(row["kl_denominator"], stats["training_tokens"] // 2 if group == "normal" else 0)
            ae = (.5 if row["rollout_id"] in ("r1", "r3", "r5", "r7") else -.5) / (.5 + 1e-6)
            self.assertAlmostEqual(row["advantages"][0], .4 * ae)
        self.assertEqual(bridge.current(self.db)["published_version"], "policy-b00001")
