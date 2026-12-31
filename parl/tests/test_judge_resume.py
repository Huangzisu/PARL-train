"""Offline failure injection for per-verdict resume and judge transport behavior."""

from concurrent.futures import CancelledError
from functools import partial
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from uitars_gigpo import advantages as adv, bridge, judge_retry, online, train


class JudgeResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "queue.sqlite3"
        self.uid = "b00004"
        self.profile = train.judge_profile("last")
        self.roll = dict(rollout_id="r01", reward=0, anchor=1, completion_ids=["a", "b", "c"],
                         steps=["Thought: First\nAction: click(1,2)", "Thought: Return\nAction: back()",
                                "Thought: Continue\nAction: click(3,4)"])
        self.group = dict(task_id="t1", task_desc="Set timer", perturbation_type="ad_popup",
                          policy_version="policy-b00003", rollouts=[self.roll])
        self.screens = dict(a="1.png", b="2.png", c="3.png")
        bridge.initialize(self.db, {"ad_popup": ["t1", "t2"]})
        self.enterContext(patch.object(judge_retry, "_delay", return_value=0))

    def run_judge(self, groups, judge, profile=None):
        with patch.object(train, "judge_rollout", partial(adv.judge_rollout, judge=judge)):
            return train.judge_groups(self.db, self.uid, groups, self.screens, profile or self.profile)

    def parts(self):
        with bridge.transaction(self.db) as con:
            return {(task, rid, role): json.loads(raw) for task, rid, role, raw in con.execute(
                "SELECT task, rollout_id, role, payload FROM judgment_parts")}

    @patch.dict("os.environ", MG_PIPELINE_JUDGE="1")
    def test_early_verdict_cached_without_opening_partial_batch_for_training(self):
        root = self.db.parent
        meta = bridge.open_batch(self.db, "base")
        uid = meta["batch_id"]
        group = dict(self.group, task_id=meta["task_ids"][0], policy_version="base")
        with bridge.transaction(self.db, write=True) as con:
            con.execute("INSERT INTO groups_data VALUES (?,?,?)", (uid, group["task_id"], json.dumps(group)))
        with self.assertRaisesRegex(ValueError, "missing"):
            bridge.get_batch(self.db, uid)
        scored = Event()

        def early(args, partial, groups):
            self.assertEqual(groups, [group])
            self.assertEqual(partial["status"], "collecting")
            bridge.store_judgment(args.db, uid, dict(group), profile=self.profile)
            scored.set()

        with patch.object(train, "judge_recorded", side_effect=early) as judge:
            with online.judge_pipeline(root, uid) as submit:
                submit()
                self.assertTrue(scored.wait(5))
                submit()
            judge.assert_called_once()
        with patch.object(train, "judge_rollout", side_effect=AssertionError("duplicate verdict")):
            self.assertEqual(train.judge_groups(self.db, uid, [group], {}, self.profile)[0]["task_id"],
                             group["task_id"])

    def test_exhausted_recovery_resumes_only_missing_call_across_tasks(self):
        # Simulate a standalone trainer reopening a pre-migration queue.
        with bridge.transaction(self.db, write=True) as con:
            con.execute("DROP TABLE judgment_parts")
        other = dict(self.roll, rollout_id="r02", steps=["Thought: Second\nAction: back()", *self.roll["steps"][1:]])
        groups = [dict(self.group, rollouts=[self.roll, other]), dict(self.group, task_id="t2", task_desc="Other")]

        def reply(prompt, payload, *, screenshots):
            if "anchor_thought" in payload:
                return {"thought": 1, "evidence": payload["anchor_thought"]}
            if "following_steps" in payload:
                return {"action": 1 if payload["task_desc"] == "Other" else -1}
            if "First" in payload["steps"][0]:
                raise TimeoutError()
            return {"recovery": None}

        with self.assertLogs(judge_retry.logger), self.assertRaises(judge_retry.JudgeUnavailable):
            self.run_judge(groups, reply)
        parts = self.parts()
        self.assertEqual(len(parts), 5)
        self.assertIsNone(parts["t1", "r02", "recovery"]["recovery"])
        self.assertNotIn(("t1", "r01", "recovery"), parts)
        self.assertIsNone(bridge.load_judgment(self.db, self.uid, groups[0], profile=self.profile))
        self.assertIsNotNone(bridge.load_judgment(self.db, self.uid, groups[1], profile=self.profile))
        finish = Mock(return_value={"recovery": {"source_step": 1, "recovery_step": 2, "confirmed_step": 3}})
        judged = self.run_judge(groups, finish)
        finish.assert_called_once()
        self.assertEqual(finish.call_args.args[1]["steps"], self.roll["steps"])
        self.assertEqual(len(finish.call_args.kwargs["screenshots"]), 3)
        self.assertEqual([r["judge_evidence"]["thought"] for r in judged[0]["rollouts"]], ["First", "Second"])
        self.assertEqual(judged[0]["rollouts"][0]["recovery"]["recovery_step"], 2)
        self.assertIsNone(judged[0]["rollouts"][1]["recovery"])
        self.assertFalse(self.parts())
        repeat = Mock()
        self.assertEqual(self.run_judge(groups, repeat), judged)
        repeat.assert_not_called()

    def test_crash_after_thought_rejects_different_input_or_profile_before_requests(self):
        def crash(prompt, payload, *, screenshots):
            if "anchor_thought" in payload:
                return {"thought": -1, "evidence": "seen"}
            self.assertEqual(self.parts()["t1", "r01", "thought"]["evidence"], "seen")
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_judge([self.group], crash)
        judge = Mock(return_value={"action": 1})
        changed = dict(self.group, rollouts=[dict(self.roll, completion_ids=["b", "a", "c"])])
        for group, profile in [(self.group, dict(self.profile, model="different")), (changed, self.profile)]:
            with self.assertRaisesRegex(ValueError, "already has scores"):
                self.run_judge([group], judge, profile)
        judge.assert_not_called()
        result = self.run_judge([self.group], judge)[0]["rollouts"][0]
        judge.assert_called_once()
        self.assertIn("following_steps", judge.call_args.args[1])
        self.assertEqual(result["anchor_scores"], {"thought": -1, "action": 1})

    def test_unknown_action_survives_interruption_before_group_commit(self):
        judge = Mock(side_effect=[{"thought": 1}, *[{"action": None}] * adv.JUDGE_ATTEMPTS])
        with patch.object(train, "store_judgment", side_effect=RuntimeError("interrupted")), \
                self.assertLogs(adv.logger), self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_judge([self.group], judge)
        self.assertEqual(len(self.parts()), 2)
        repeat = Mock()
        result = self.run_judge([self.group], repeat)[0]["rollouts"][0]
        repeat.assert_not_called()
        self.assertIsNone(result["anchor_scores"]["action"])

    def test_persistent_outage_never_creates_missing_scores(self):
        judge = Mock(side_effect=ConnectionResetError())
        with self.assertLogs(judge_retry.logger), self.assertRaisesRegex(judge_retry.JudgeUnavailable, "role=thought"):
            self.run_judge([self.group], judge)
        self.assertEqual(judge.call_count, judge_retry.NETWORK_ATTEMPTS)
        self.assertFalse(self.parts())
        self.assertIsNone(bridge.load_judgment(self.db, self.uid, self.group, profile=self.profile))

    def test_output_recheck_is_independent_of_network_retries(self):
        judge = Mock(side_effect=[TimeoutError(), {"thought": None}, ConnectionResetError(),
                                  {"thought": 1}, {"action": 1}])
        with self.assertLogs(level="WARNING"):
            result = self.run_judge([self.group], judge)[0]["rollouts"][0]
        self.assertEqual(result["anchor_scores"], {"thought": 1, "action": 1})
        prompts = [call.args[0] for call in judge.call_args_list]
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[2], prompts[3])
        self.assertIn("第 2 次评判", prompts[2])

    def test_group_insert_and_partial_cleanup_are_atomic(self):
        with bridge.transaction(self.db, write=True) as con:
            con.execute("""CREATE TRIGGER fail_cleanup BEFORE DELETE ON judgment_parts
                           BEGIN SELECT RAISE(ABORT, 'simulated rollback'); END""")
        judge = Mock(side_effect=[{"thought": 1}, {"action": 1}])
        with self.assertRaisesRegex(sqlite3.IntegrityError, "simulated rollback"):
            self.run_judge([self.group], judge)
        self.assertIsNone(bridge.load_judgment(self.db, self.uid, self.group, profile=self.profile))
        self.assertEqual(len(self.parts()), 2)
        with bridge.transaction(self.db, write=True) as con:
            con.execute("DROP TRIGGER fail_cleanup")
        repeat = Mock()
        self.run_judge([self.group], repeat)
        repeat.assert_not_called()
        self.assertFalse(self.parts())


class JudgeRetryTest(unittest.TestCase):
    def test_no_retry_for_exhausted_billing_quota(self):
        import httpx
        import openai

        response = httpx.Response(429, request=httpx.Request("POST", "https://judge.invalid"))
        error = openai.RateLimitError("test", response=response, body={"code": "insufficient_quota"})
        send = Mock(side_effect=error)
        with patch.object(judge_retry, "_delay", return_value=0), self.assertRaises(openai.RateLimitError):
            judge_retry.request_with_retry(send, "test", {}, label="test")
        send.assert_called_once()

    def test_real_sdk_transient_errors_reuse_request_and_auth_errors_stop(self):
        import httpx
        import openai

        requests = []
        statuses = iter([httpx.ReadTimeout, httpx.RemoteProtocolError, 429, 503, 200, 401])

        def handle(request):
            requests.append(request.content)
            status = next(statuses)
            if isinstance(status, type):
                raise status("synthetic error", request=request)
            if status != 200:
                return httpx.Response(status, headers={"retry-after": "15"}, json={"error": {"message": "test"}})
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                          "message": {"content": '{"thought":1}'}}]})

        client = openai.OpenAI(base_url="https://judge.invalid/v1", api_key="placeholder", max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(handle)))
        self.addCleanup(client.close)
        stop = Mock()
        stop.is_set.return_value = stop.wait.return_value = False
        request = partial(judge_retry.request_with_retry, adv.call_judge, "test", {}, label="test", stop=stop)
        with patch.object(adv, "_judge_client", return_value=(client, "mock")):
            with self.assertLogs(judge_retry.logger):
                self.assertEqual(request(), {"thought": 1})
            self.assertEqual(len(requests), 5)
            self.assertEqual(len(set(requests)), 1)
            self.assertEqual(stop.wait.call_count, 4)
            self.assertGreaterEqual(stop.wait.call_args_list[2].args[0], 15)
            with self.assertRaises(openai.AuthenticationError):
                request()
            self.assertEqual(len(requests), 6)

    def test_shutdown_interrupts_backoff(self):
        stop = Event()

        def disconnected(prompt, payload):
            stop.set()
            raise TimeoutError()

        with self.assertLogs(judge_retry.logger), self.assertRaises(CancelledError):
            judge_retry.request_with_retry(disconnected, "test", {}, label="test", stop=stop)
