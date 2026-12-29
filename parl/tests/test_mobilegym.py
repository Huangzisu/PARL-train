"""Contract tests for the new local sampling path. No GPU or external service."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from threading import Event
from unittest.mock import Mock, patch
import unittest

from uitars_gigpo import advantages, bridge, online, state_gt
from uitars_gigpo.models import GUI_OWL


class MobileGymTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "queue.sqlite3"
        self.tasks = list(state_gt.manifest().values())

    def test_no_replacement_and_resume(self):
        def build():
            return bridge.initialize(self.db, self.tasks, batch_size=8, schedule="split", backbone=GUI_OWL)
        self.assertEqual(build()["batches"], 240)
        self.assertEqual(build()["task_conditions"], 1920)
        with bridge.transaction(self.db) as con:
            batches = [(k, json.loads(ids)) for k,ids in con.execute("SELECT kind,tasks FROM batches ORDER BY idx")]
        for kind in state_gt.SPEC["types"]:
            ids = [k for pert, tasks in batches if pert == kind for k in tasks]
            self.assertCountEqual(ids, state_gt.manifest().keys())
        for start in range(0,240,12):
            self.assertEqual(len({k for _, tasks in batches[start:start+12] for k in tasks}),96)
        meta = bridge.open_batch(self.db, "base")
        self.assertEqual(meta["schedule"],"split")
        with self.assertRaisesRegex(ValueError, "state evidence"):
            bridge.put_group(self.db,meta["batch_id"],dict(task_id=meta["task_ids"][0],rollouts=[{"completion_ids":["x"]}]))

    def test_unavailable_sampler_does_not_advance_policy(self):
        bridge.initialize(self.db,self.tasks,batch_size=8,schedule="split",backbone=GUI_OWL)
        ready = Event()
        @contextmanager
        def policy(*args, **kwargs):
            yield Mock(poll=lambda:None)
        @contextmanager
        def child(cmd,env,logfile):
            self.assertTrue(ready.is_set())
            self.assertNotIn("JUDGE_API_KEY", env)
            self.assertIn("../mg_train/sample.sh",cmd)
            self.assertIn("b00001",cmd)
            yield Mock(poll=lambda: 1)
        with patch.object(online,"policy",policy), patch.object(online,"child",child), \
             patch.object(online,"update") as update, patch.object(online,"log"), \
             patch("uitars_gigpo.recording._tokenizer"), patch("uitars_gigpo.online.shutil.disk_usage") as disk:
            disk.return_value.free = 100 * 1024**3
            with self.assertRaisesRegex(RuntimeError,"Sampling interrupted"):
                online.drive(self.root,ready,port=18200,keep=1,limit=1,sampler_port=18211,backbone=GUI_OWL)
            update.assert_not_called()
        self.assertFalse(ready.is_set())
        self.assertEqual(bridge.current(self.db)["status"], "collecting")

    @staticmethod
    def group():
        origin = {"app":"clock","path":"/"}
        events = [dict(before=a,after=b,event=c,button=d,action=e,route=origin,step=i)
                  for i,(a,b,c,d,e) in enumerate([
                      ("dialog","panel","open","View offer","CLICK"),
                      ("panel","closed","return","Back","BACK"),
                      ("closed","closed","outside",None,"COMPLETE")],2)]
        row = dict(reward=0, anchor=2, completion_ids=list("1234"),
                   steps=["Go", "Thought: See offer\nAction: click()", "Thought: Go back\nAction: back()", "Finish"],
                   intervention={"origin":origin,"events":events})
        return dict(perturbation_type="ad_popup",mobilegym={"schema":1},rollouts=[row])

    def test_language_judge_cannot_override_browser_action(self):
        group = self.group()
        for intent in (-1,1):
            calls = []
            def judge(prompt, payload, screenshots):
                calls.append(screenshots)
                if "candidate_thought" in payload:
                    return {"recovery":intent}
                return {"thought":1}
            out = advantages.judge_rollout(group,0,judge=judge,screens_by_id=dict(zip("1234","abcd")))
            self.assertEqual(calls,[[(2,"b")],[(3,"c")]])
            self.assertEqual(out["anchor_scores"],dict(thought=1,action=-1))
            self.assertEqual(bool(out["recovery"]),intent == 1)

    def test_no_reward_for_passive_timeout_or_wrong_route(self):
        roll = self.group()["rollouts"][0]
        roll["intervention"]["events"][1]["route"]={"app":"other","path":"/"}
        self.assertIsNone(state_gt.score_state("ad_popup",roll)[2])
        roll = self.group()["rollouts"][0]
        events = roll["intervention"]["events"]
        events[0]["button"]="Update now"
        events[1].update(event="auto",button=None,action="WAIT")
        self.assertIsNone(state_gt.score_state("app_update_double",roll)[2])
        events[0]["button"]="Later"
        with self.assertRaisesRegex(ValueError,"invalid panel"):
            state_gt.score_state("app_update_double",roll)

    def test_coefficients(self):
        self.assertEqual((advantages.DEFAULT_LOCAL_EPISODE_WEIGHT, advantages.DEFAULT_OMEGA,
                          advantages.DEFAULT_RECOVERY_WEIGHT, advantages.RECOVERY_REWARD),(1.,2.,1.5,.75))

    def test_fixed_inputs_independent_of_model_rng_and_task_order(self):
        from uitars_gigpo.models import UI_TARS
        from uitars_gigpo.fixed_plan import read_plan
        expected = read_plan()
        with patch.object(bridge, "_mixed_plan", side_effect=AssertionError("unexpected reshuffle")):
            for backbone, seed, tasks in [(GUI_OWL, 42, self.tasks), (UI_TARS, 777, self.tasks[::-1])]:
                db = self.root / (backbone.key + ".sqlite3")
                bridge.initialize(db, tasks, schedule="split", seed=seed, backbone=backbone)
                with bridge.transaction(db) as con:
                    batches = [(uid, kind, json.loads(ids)) for uid, kind, ids in con.execute(
                        "SELECT batch_id,kind,tasks FROM batches ORDER BY idx")]
                self.assertEqual(batches, [(uid, kind, ids) for uid, (kind, ids) in expected.batches.items()])
                meta = bridge.open_batch(db, "base")
                self.assertEqual(meta["input_fingerprint"], expected.fingerprint)
                self.assertEqual(meta["task_ids"], expected.batches["b00001"][1])

    def test_input_drift_and_modified_queue_rejected(self):
        from uitars_gigpo.fixed_plan import FILES, ROOT, read_plan
        for name in (*FILES, "experiment.sha256"):
            (self.root / name).write_bytes((ROOT / name).read_bytes())
        for name in FILES:
            path = self.root / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "input changed"):
                read_plan(self.root)
            path.write_bytes(original)
        changed = [dict(self.tasks[0], params={"test": True}), *self.tasks[1:]]
        with self.assertRaisesRegex(ValueError, "fixed 160"):
            bridge.initialize(self.db, changed, schedule="split")
        bridge.initialize(self.db, self.tasks, schedule="split")
        with bridge.transaction(self.db, write=True) as con:
            con.execute("UPDATE batches SET tasks='[]' WHERE idx=239")
        with self.assertRaisesRegex(ValueError, "Saved MobileGym queue"):
            bridge.initialize(self.db, self.tasks, schedule="split")

    def test_seed_and_retries_are_auditable(self):
        uid, (kind, tasks) = next(iter(state_gt.FIXED.batches.items()))
        group = dict(task_id=tasks[0], policy_version="base", perturbation_type=kind)
        rid = "r01"
        target = state_gt.scheduled(tasks[0], kind, rid)
        roll = dict(rollout_id=rid, attempt=2, missed_attempts=[dict(reason="COMPLETE",
                    target=target, completion_ids=["miss"])], completion_ids=["1","2","3"])
        bridge.initialize(self.db, self.tasks, schedule="split")
        with bridge.transaction(self.db, write=True) as con:
            for attempt, ids in [(1, ["miss"]), (2, roll["completion_ids"])]:
                for t, cid in enumerate(ids, 1):
                    seed = state_gt.generation_seed(uid, tasks[0], rid, attempt, t)
                    con.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?)",
                                (cid, uid, "base", "text", json.dumps({"sampling_seed": seed}),
                                 tasks[0] if attempt == 2 else None))
            state_gt.validate_attempts(con, uid, group, roll)
            with self.assertRaisesRegex(ValueError, "retry history"):
                state_gt.validate_attempts(con,uid,group,dict(roll, missed_attempts=[]))
            roll["missed_attempts"][0]["reason"] = "low_reward"
            with self.assertRaisesRegex(ValueError, "invalid reason"):
                state_gt.validate_attempts(con,uid,group,roll)
            roll["missed_attempts"][0]["reason"] = "ABORT"
            con.execute("UPDATE decisions SET replay='{}' WHERE completion_id='1'")
            with self.assertRaisesRegex(ValueError, "generation seed"):
                state_gt.validate_attempts(con,uid,group,roll)
