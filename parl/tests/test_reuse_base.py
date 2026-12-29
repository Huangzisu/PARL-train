"""Base import and online handoff without a model server, external judge or optimizer."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from uitars_gigpo import bridge, online, reuse_base, train
from uitars_gigpo.models import GUI_OWL, UI_TARS


class ReuseBaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "old"
        self.root = Path(tmp.name) / "new"
        self.src = self.source / "queue.sqlite3"
        self.db = self.root / "queue.sqlite3"
        self.enterContext(patch.dict(os.environ, JUDGE_MODEL="test-model"))
        self.enterContext(patch.object(online, "log"))
        self.tasks = json.loads((online.PROJECT / "tasks_sub.json").read_text())
        bridge.initialize(self.src, self.tasks)
        meta = bridge.open_batch(self.src, "base")
        self.image = self.source / "media" / (hashlib.sha256(b"screen").hexdigest() + ".png")
        self.image.parent.mkdir()
        self.image.write_bytes(b"screen")
        replay = json.dumps(dict(prompt_ids=[1], response_ids=[2], token_roles=["action"],
                                 images=[self.image.name], old_log_probs=[-.1])).encode()
        profile = train.judge_profile("last")
        desc = {t["task_id"]: t["task_desc"] for t in self.tasks}
        with bridge.transaction(self.src, write=True) as con:
            for task, kind in meta["perturbation_by_task"].items():
                rolls = []
                for j in range(8):
                    cid = f"{task}-{j}"
                    rolls.append(dict(rollout_id=str(j), anchor=None, reward=j % 2,
                                      steps=["Action: back()"], completion_ids=[cid]))
                    con.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?)",
                                (cid, "b00001", "base", "Action: back()", replay, task))
                group = dict(task_id=task, task_desc=desc[task], policy_version="base",
                             perturbation_type=kind, rollouts=rolls)
                con.execute("INSERT INTO groups_data VALUES('b00001',?,?)", (task, json.dumps(group)))
                for roll in rolls:
                    roll.update(anchor_scores=dict(thought=None, action=None), recovery=None)
                con.execute("INSERT INTO judgments VALUES('b00001',?,?)",
                            (task, json.dumps(dict(group, judge_profile=profile))))
            con.execute("INSERT INTO decisions VALUES('orphan','b00001','base','x',?,NULL)", (replay,))
            con.execute("INSERT INTO decisions VALUES('later','b00002','policy-b00001','x',?,?)", (replay, task))
        bridge.mark_trained(self.src, "b00001", "policy-b00001")
        bridge.open_batch(self.src, "policy-b00001")

    def test_base_only_then_serve_new_policy_and_resume_collecting_batch(self):
        old = self.src.read_bytes()
        info = reuse_base.prepare(self.source, self.root, UI_TARS)
        self.assertEqual((info["groups"], info["steps"], info["screenshots"]), (96, 768, 1))
        self.assertEqual(bridge.current(self.db)["status"], "ready")
        self.assertFalse((self.root / "checkpoints").exists())
        with bridge.transaction(self.db) as con:
            self.assertEqual(con.execute("SELECT count(*) FROM decisions").fetchone()[0], 768)
            self.assertEqual(con.execute("SELECT count(*) FROM judgments").fetchone()[0], 96)
        self.assertEqual(reuse_base.prepare(self.source, self.root, UI_TARS), info)
        self.assertEqual(self.src.read_bytes(), old)
        self.image.unlink()
        self.assertEqual((self.root / "media" / self.image.name).read_bytes(), b"screen")
        sequence = []

        def update(root, uid, **kwargs):
            self.assertEqual(bridge.current(self.db)["policy_version"], "base")
            sequence.append(uid)
            dest = root / "checkpoints" / "policy-b00001"
            dest.mkdir(parents=True)
            (dest / "batch.json").write_text(json.dumps(dict(
                spec=dict(parent_version="base"), actor=dict(optimizer_steps=1), advantages=dict(success_rate=.5))))
            bridge.mark_trained(self.db, uid, dest.name)

        @contextmanager
        def policy(root, port, version, **kw):
            sequence.append(version)
            yield Mock(poll=lambda: None)

        with patch.object(online, "update", update), patch.object(online, "policy", policy), \
             patch.object(online.time, "sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            online.drive(self.root, threading.Event(), port=8000, keep=0, limit=0)
        self.assertEqual(sequence, ["b00001", "policy-b00001"])
        self.assertEqual(reuse_base.prepare(self.source, self.root, UI_TARS), info)
        state = bridge.current(self.db)
        self.assertEqual((state["batch_id"], state["received"], state["policy_version"]),
                         ("b00002", 0, "policy-b00001"))

    def test_fail_closed_without_publishing_partial_run(self):
        with self.assertRaisesRegex(ValueError, "different model"):
            reuse_base.prepare(self.source, self.root, GUI_OWL)
        with patch.dict(os.environ, JUDGE_MODEL="changed"), self.assertRaisesRegex(ValueError, "judge"):
            reuse_base.prepare(self.source, self.root, UI_TARS)
        self.image.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Screenshot"):
            reuse_base.prepare(self.source, self.root, UI_TARS)
        self.assertFalse(self.root.exists())
        self.root.mkdir()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            reuse_base.prepare(self.source, self.root, UI_TARS)
        with self.assertRaisesRegex(ValueError, "separate"):
            reuse_base.prepare(self.source, self.source, UI_TARS)

    def test_launch_routes_to_the_existing_controller(self):
        for model, flags in (("gui-owl", []), ("ui-tars", []), ("gui-owl", ["--nokl"]), ("ui-tars", ["--nokl"])):
            with patch("sys.argv", ["reuse_base", model, *flags]), patch.dict(os.environ, JUDGE_MODEL=""), \
                 patch.object(reuse_base, "prepare", return_value={"judge_profile": {"model": "saved"}}), \
                 patch.object(os, "execvp") as launch:
                reuse_base.main()
                self.assertEqual(os.environ["JUDGE_MODEL"], "saved")
                argv = launch.call_args.args[1]
                self.assertEqual(argv[:2], ["bash", "scripts/run_online.sh"])
                args = online.parse_args(argv[2:])
                self.assertEqual((args.model, args.run_dir), (model, Path("run") / f"{model}-v2"))
                self.assertTrue(args.shared_anchor)
                self.assertEqual(args.nokl, bool(flags))
                self.assertEqual((args.keep_merged, args.stop_after_policy, args.max_batches), (0, 0, 0))
