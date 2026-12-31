"""Exercise the online scheduler without model weights or external API requests."""

from contextlib import contextmanager
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from uitars_gigpo import bridge, online, train
from uitars_gigpo.models import GUI_OWL, UI_TARS, processor_kwargs


class OnlineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "queue.sqlite3"
        self.ready = threading.Event()
        self.versions = []
        self.updates = []
        self.args = dict(port=8000, keep=2, limit=0, poll=0)

    @contextmanager
    def policy(self, root, port, version, *, backbone):
        self.assertEqual(backbone, self.args.get("backbone", UI_TARS))
        self.assertFalse(self.ready.is_set())
        self.versions.append(version)
        proc = Mock()
        proc.poll.return_value = None
        yield proc
        self.assertFalse(self.ready.is_set())

    def collect(self, _):
        self.assertTrue(self.ready.is_set())
        meta = bridge.current(self.db)
        self.assertEqual(meta["policy_version"], self.versions[-1])
        self.assertEqual(meta["max_context"], 16384)
        self.assertEqual(meta["status"], "collecting")
        # Only the scheduler is under test here. Recorded conversation binding is tested separately.
        with bridge.transaction(self.db, write=True) as con:
            con.executemany("INSERT INTO groups_data VALUES (?,?,?)",
                            [(meta["batch_id"], task, b"{}") for task in meta["missing_task_ids"]])

    def update(self, root, uid, cache_merged, *, backbone, shared_anchor, nokl):
        self.assertFalse(self.ready.is_set())
        self.assertEqual(shared_anchor, self.args.get("shared_anchor", False))
        self.assertEqual(nokl, self.args.get("nokl", False))
        meta = bridge.current(self.db)
        self.assertEqual(meta["model_key"], backbone.key)
        self.assertEqual(meta["model"], backbone.served_name(meta["policy_version"]))
        self.assertEqual(meta["status"], "ready")
        self.assertEqual(meta["batch_id"], uid)
        self.assertEqual(meta["received"], len(meta["task_ids"]))
        self.assertNotIn(uid, self.updates)
        self.updates.append(uid)
        version = "policy-" + uid
        dest = root / "checkpoints" / version
        (dest / "merged").mkdir(parents=True)
        (dest / "adapter").mkdir()
        for name in ("optimizer.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
            (dest / name).touch()
        (dest / "batch.json").write_text(json.dumps({
            "merged_cache": cache_merged,
            "spec": {"batch_id": uid, "policy_version": version, "parent_version": meta["policy_version"]},
            "actor": {"optimizer_steps": 1}, "advantages": {"success_rate": .5},
        }))
        bridge.mark_trained(self.db, uid, version)

    def drive(self, update=None):
        with patch.object(online, "policy", self.policy), patch.object(online, "log"), \
             patch.object(online.time, "sleep", self.collect), patch.object(online, "update", update or self.update):
            return online.drive(self.root, self.ready, **self.args)

    def test_all_60_batches_from_partial_collection_and_pause(self):
        catalog = json.loads((online.PROJECT / "tasks_sub.json").read_text())
        plan = bridge.initialize(self.db, catalog, schedule="serial")
        self.assertEqual(plan["batches"], 60)
        self.assertEqual(bridge.initialize(self.db, catalog), plan)
        with self.assertRaisesRegex(ValueError, "different plan"):
            bridge.initialize(self.db, catalog, schedule="mixed")
        first = bridge.open_batch(self.db, "base")
        with bridge.transaction(self.db, write=True) as con:
            con.execute("INSERT INTO groups_data VALUES (?,?,?)",
                        (first["batch_id"], first["task_ids"][0], b"{}"))
        self.args["limit"] = 1
        self.assertFalse(self.drive())
        self.assertEqual(bridge.current(self.db)["status"], "trained")
        self.args["limit"] = 0
        self.assertTrue(self.drive())
        self.assertTrue(self.drive())  # a completed queue is idempotent
        self.assertEqual(self.updates, [f"b{i:05d}" for i in range(1, 61)])
        self.assertEqual(self.versions, ["base"] + ["policy-" + uid for uid in self.updates[:-1]])
        self.assertEqual(bridge.current(self.db)["status"], "complete")
        with bridge.transaction(self.db) as con:
            kinds = [row[0] for row in con.execute("SELECT kind FROM batches ORDER BY idx")]
        self.assertEqual(kinds, [kind for kind in bridge.perturbation_config()["perturbations_list"]
                                 for _ in range(5)])
        ckpts = self.root / "checkpoints"
        self.assertEqual(len(list(ckpts.glob("*/optimizer.pt"))), 60)
        self.assertEqual(len(list(ckpts.glob("*/adapter/adapter_model.safetensors"))), 60)
        self.assertEqual({p.parent.name for p in ckpts.glob("*/merged")}, {"policy-b00059", "policy-b00060"})

    def test_mixed_pilot_pauses_at_absolute_policy_then_resumes(self):
        catalog = json.loads((online.PROJECT / "tasks_sub.json").read_text())
        plan = bridge.initialize(self.db, catalog)
        self.assertEqual(plan["batches"], 20)
        self.args["stop_after"] = 2
        self.args["limit"] = 1
        self.assertFalse(self.drive())
        self.assertEqual(self.updates, ["b00001"])
        self.assertEqual(bridge.initialize(self.db, catalog), plan)
        self.assertFalse(self.drive())
        self.assertFalse(self.drive())
        self.assertEqual(self.versions, ["base", "policy-b00001"])
        self.assertEqual(bridge.current(self.db)["published_version"], "policy-b00002")
        self.assertEqual(bridge.current(self.db)["status"], "trained")
        self.args.update(stop_after=0, limit=0)
        self.assertTrue(self.drive())
        self.assertEqual(self.updates, [f"b{i:05d}" for i in range(1, 21)])
        self.assertEqual(bridge.current(self.db)["status"], "complete")

    def test_failed_training_leaves_ready_and_resumes_without_resampling(self):
        bridge.initialize(self.db, {"pop": ["a", "b"]}, batch_size=1)
        with self.assertRaisesRegex(RuntimeError, "offline"):
            self.drive(Mock(side_effect=RuntimeError("offline")))
        self.assertEqual(bridge.current(self.db)["status"], "ready")
        self.assertTrue(self.drive())
        self.assertEqual(self.versions, ["base", "policy-b00001"])
        self.assertEqual(self.updates, ["b00001", "b00002"])

    @patch.dict("os.environ", MG_GPUS="4", MG_RESIDENT="1")
    def test_resident_rotation_and_pause(self):
        bridge.initialize(self.db, {"pop": ["a", "b", "c"]}, batch_size=1)
        self.args.update(keep=1, limit=2)
        exports = []

        def install(request, timeout):
            self.assertFalse(self.ready.is_set())
            version = json.loads(request.data)["version"]
            self.versions.append(version)
            return io.BytesIO(json.dumps({"model": UI_TARS.served_name(version)}).encode())

        def update(*args, learners, export, **kwargs):
            exports.append(export)
            self.update(*args, **kwargs)

        @contextmanager
        def start(root, port, version, *, resident_env):
            with self.policy(root, port, version, backbone=UI_TARS) as proc:
                yield proc

        with patch.object(online, "policy", side_effect=start) as launches, \
             patch.object(online, "wait_policy"), patch.object(online.time, "sleep", self.collect), \
             patch.object(online, "update", update), patch.object(online, "check_parent"), \
             patch("urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect = install
            self.assertFalse(online.drive(self.root, self.ready, **self.args))
            self.assertEqual(launches.call_count, 1)
            self.assertEqual(self.versions, ["base", "policy-b00001"])
            self.assertEqual(exports, [False, True])
            opener.return_value.open.side_effect = RuntimeError("replica mismatch")
            with self.assertRaisesRegex(RuntimeError, "replica mismatch"):
                online.drive(self.root, self.ready, **self.args)
            self.assertFalse(self.ready.is_set())
            self.assertEqual(bridge.current(self.db)["published_version"], "policy-b00002")
            self.assertEqual(self.updates, ["b00001", "b00002"])

    def test_model_switch_and_queue_ownership(self):
        self.assertEqual(online.parse_args([]).run_dir, online.PROJECT / "run")
        self.assertFalse(online.parse_args([]).nokl)
        self.assertFalse(online.parse_args([]).shared_anchor)
        args = online.parse_args(["--model", "gui-owl"])
        self.assertEqual(args.run_dir, online.PROJECT / "run" / GUI_OWL.name)
        catalog = json.loads((online.PROJECT / "tasks_sub.json").read_text())
        bridge.initialize(self.db, catalog, backbone=GUI_OWL)
        self.args.update(backbone=GUI_OWL, limit=1)
        self.assertFalse(self.drive())
        with self.assertRaisesRegex(ValueError, "belongs to"):
            bridge.initialize(self.db, catalog)
        bridge.initialize(self.db, catalog, backbone=GUI_OWL)
        self.args["shared_anchor"] = online.parse_args(["--model", "gui-owl", "--shared-anchor"]).shared_anchor
        self.args["nokl"] = online.parse_args(["--model", "gui-owl", "--nokl"]).nokl
        self.assertTrue(self.args["nokl"])
        self.assertTrue(self.args["shared_anchor"])
        self.assertFalse(self.drive())
        self.assertEqual(self.versions, ["base", "policy-b00001"])
        # A pre-switch queue has no model column. Its assignments stay identical.
        old = self.root / "old.sqlite3"
        bridge.initialize(old, catalog)
        with bridge.transaction(old, write=True) as con:
            con.execute("ALTER TABLE config DROP COLUMN model_key")
        with self.assertRaisesRegex(ValueError, "belongs to"):
            bridge.initialize(old, catalog, backbone=GUI_OWL)
        bridge.initialize(old, catalog)
        self.assertEqual(bridge.open_batch(old, "base")["model_key"], "ui-tars")
        with bridge.transaction(old) as a, bridge.transaction(self.db) as b:
            sql = "SELECT tasks FROM batches ORDER BY idx"
            self.assertEqual(a.execute(sql).fetchall(), b.execute(sql).fetchall())

    @unittest.skipUnless((GUI_OWL.dependencies / "transformers").is_dir(), "requires local Owl dependencies")
    def test_owl_serving_and_training_match(self):
        checkpoint = self.root / "checkpoints/policy-b00001"
        (checkpoint / "merged").mkdir(parents=True)
        (checkpoint / "merged/config.json").touch()
        (checkpoint / "batch.json").write_text(json.dumps({
            "spec": {"base_model": str(GUI_OWL.path), "policy_version": checkpoint.name}}))
        with self.assertRaisesRegex(ValueError, "base model"), online.policy(self.root, 8000, checkpoint.name):
            pass
        with patch.object(online, "child") as child, patch.object(online, "log"), \
             patch.object(online, "wait_policy") as wait:
            child.return_value.__enter__.return_value.wait.return_value = 0
            for version, path in [("base", GUI_OWL.path), (checkpoint.name, checkpoint / "merged")]:
                with online.policy(self.root, 8000, version, backbone=GUI_OWL):
                    pass
                self.assertEqual(wait.call_args.kwargs["backbone"], GUI_OWL)
                cmd, env, _ = child.call_args.args
                self.assertNotIn("JUDGE_API_KEY", env)
                env["VLLM_BIN"] = "/bin/echo"
                serve = subprocess.check_output(cmd, cwd=online.PROJECT, env=env, text=True)
                self.assertIn(f"serve {path} --served-model-name {GUI_OWL.served_name(version)} ", serve)
                self.assertIn("--mm-processor-kwargs " + json.dumps(processor_kwargs("qwen3_vl")), serve)
                self.assertIn("--max-model-len 16384", serve)
            online.update(self.root, "b00002", True, backbone=GUI_OWL)
            cmd, train_env, _ = child.call_args.args
            self.assertEqual(train_env["PYTHONPATH"], env["PYTHONPATH"])
            self.assertEqual(train_env["PYTHONPATH"].split(":")[0], str(GUI_OWL.dependencies))
            self.assertEqual(cmd[cmd.index("--base-model") + 1], str(GUI_OWL.path))
            self.assertEqual(cmd[cmd.index("--world-size") + 1], "2")

    def test_manual_exports_and_exclusive_lock(self):
        with online.exclusive(self.root):
            with self.assertRaises(RuntimeError), online.exclusive(self.root):
                pass
        bridge.initialize(self.db, {"pop": ["a", "b", "c"]}, batch_size=1)
        self.args["keep"] = 0
        self.assertTrue(self.drive())
        online.expire_exports(self.root, 1)
        self.assertEqual(len(list((self.root / "checkpoints").glob("*/merged"))), 3)

    def test_refuse_wrong_version_or_context(self):
        proc = Mock()
        proc.poll.return_value = None
        for version, size in [("old", 16384), ("base", 32768)]:
            data = {"data": [{"id": "ui-tars-1.5-7b--" + version, "max_model_len": size}]}
            with patch("urllib.request.build_opener") as opener, self.assertRaisesRegex(RuntimeError, "Expected"):
                opener.return_value.open.return_value = io.BytesIO(json.dumps(data).encode())
                online.wait_policy(proc, 8000, "base", "fake.log")

    @patch.dict("os.environ", MG_GPUS="4")
    def test_four_gpu_sampling_and_training(self):
        with patch.object(online, "child") as child, patch.object(online, "log"), \
             patch.object(online, "wait_policy"):
            child.return_value.__enter__.return_value.wait.return_value = 0
            with online.policy(self.root, 8000, "base"):
                cmd, env, _ = child.call_args.args
                self.assertEqual(env["SERVE_GPU"], "0,1,2,3")
                args = subprocess.check_output(cmd, cwd=online.PROJECT,
                                               env={**env, "VLLM_BIN": "/bin/echo"}, text=True).split()
                self.assertEqual(args[args.index("--data-parallel-size") + 1], "4")
            online.update(self.root, "b00001", True, shared_anchor=True, nokl=True)
            cmd, env, _ = child.call_args.args
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
            self.assertEqual(cmd[cmd.index("--world-size") + 1], "4")

    def test_actual_serve_script_and_training_flags(self):
        cmd = subprocess.check_output(["bash", "scripts/serve_policy.sh", "base"], cwd=online.PROJECT,
                                      env={"VLLM_BIN": "/bin/echo", "PATH": "/usr/bin:/bin"}, text=True).split()
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "16384")
        self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "8192")
        with patch.object(online, "child") as child, patch.object(online, "log"):
            child.return_value.__enter__.return_value.wait.return_value = 0
            online.update(self.root, "b00001", True)
            cmd, env, logfile = child.call_args.args
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
            self.assertEqual(cmd[cmd.index("--world-size") + 1], "2")
            self.assertEqual(cmd[cmd.index("--max-context") + 1], "16384")
            self.assertEqual(cmd[cmd.index("--judge-images") + 1], "last")
            self.assertIn("--cache-merged", cmd)
            self.assertNotIn("--shared-anchor", cmd)
            self.assertNotIn("--nokl", cmd)
            online.update(self.root, "b00002", True, shared_anchor=True, nokl=True)
            self.assertIn("--shared-anchor", child.call_args.args[0])
            self.assertIn("--nokl", child.call_args.args[0])
        row = {"images": [], "prompt_ids": [1] * 16383, "response_ids": [2]}
        train.resolve_media([row], self.root, train.MAX_CONTEXT, 5)
        row["response_ids"].append(3)
        with self.assertRaisesRegex(ValueError, "max-context"):
            train.resolve_media([row], self.root, train.MAX_CONTEXT, 5)
