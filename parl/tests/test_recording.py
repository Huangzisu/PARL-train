"""Local checks of inference capture and the input to one learner update."""

import base64
from functools import partial
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from uitars_gigpo import bridge, recording, train
from uitars_gigpo.models import GUI_OWL
from uitars_gigpo.advantages import ACTION_PROMPT, THOUGHT_PROMPT, judge_group, judge_rollout


@unittest.skipUnless((recording.BASE_MODEL / "tokenizer.json").exists(), "requires UI-TARS tokenizer")
class RecordingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(
            db=root / "queue.sqlite3", batch_id="b00001", media_root=root / "media",
            max_context=recording.MAX_CONTEXT, max_images=5, output_root=root / "checkpoints",
            base_model=recording.BASE_MODEL, lr=1e-5, omega=train.DEFAULT_OMEGA, epsilon=1e-6,
            local_episode_weight=train.DEFAULT_LOCAL_EPISODE_WEIGHT, alpha_rec=0.75,
            recovery_weight=train.DEFAULT_RECOVERY_WEIGHT, prepare_only=True,
        )
        bridge.initialize(self.args.db, {"ad_popup": ["timer"]}, group_size=2)
        bridge.open_batch(self.args.db, "base")
        self.request = {
            "model": "ui-tars-1.5-7b--base",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}},
                {"type": "text", "text": "Set a timer."},
            ]}],
        }

    def capture(self, cid, text, *, upstream_text=None):
        tokenizer = recording._tokenizer(self.args.base_model)
        ids = tokenizer.encode(text).ids + [tokenizer.token_to_id("<|im_end|>")]
        choice = {"message": {"content": text if upstream_text is None else upstream_text}, "token_ids": ids,
                  "logprobs": {"content": [{"logprob": -0.5} for _ in ids]}}
        upstream = {"id": cid, "model": self.request["model"], "prompt_token_ids": [1, 151655, 2],
                    "choices": [choice]}
        with patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(json.dumps(upstream).encode())
            result = bridge.record_chat(self.args.db, self.request, "http://localhost/v1/chat/completions",
                                        self.args.media_root)
            payload = json.loads(opener.return_value.open.call_args.args[0].data)
            self.assertTrue(payload["logprobs"] and payload["return_token_ids"])
            self.assertEqual(result["id"], cid)
            self.assertNotIn("prompt_token_ids", result)
            return result["choices"][0]["message"]["content"]

    def test_simulator_and_recorded_answer_follow_sampled_ids(self):
        text = "Thought: 返回。\nAction: press_back()"
        answer = self.capture("conflict", text, upstream_text="Action: press_home()")
        self.assertEqual(answer, text)
        with bridge.transaction(self.args.db) as con:
            row = con.execute("SELECT answer, replay FROM decisions WHERE completion_id='conflict'").fetchone()
        self.assertEqual(row["answer"], answer)
        step = json.loads(row["replay"])
        tok = recording._tokenizer(self.args.base_model)
        ids = tok.encode(text).ids + [tok.token_to_id("<|im_end|>")]
        self.assertEqual(step["response_ids"], ids)
        self.assertEqual(step["old_log_probs"], [-0.5] * len(ids))
        self.assertEqual(step["token_roles"][-1], "ignore")

    def test_replay_token_alignment_and_single_update(self):
        # Interleave two environments so arrival order differs from rollout order.
        self.capture("a1", "Thought: Ad, tap the banner.\nAction: click(1,2)")
        self.capture("b1", "Thought: 关闭广告。\nAction: click(3,4)")
        self.capture("a2", "Thought: Still here, retry.\nAction: click(3,4)")
        self.capture("b2", "Thought: Timer is back.\nAction: click(1,1)")
        self.capture("a3", "Thought: Timer is back.\nAction: click(1,1)")
        self.assertEqual(len(list(self.args.media_root.iterdir())), 1)
        group = dict(task_id="timer", rollouts=[
            dict(rollout_id="r01", reward=1, anchor=1, completion_ids=["a1", "a2", "a3"]),
            dict(rollout_id="r02", rewards=0, anchor=1, completion_ids=["b1", "b2"]),
        ])
        submit = partial(bridge.put_group, self.args.db, self.args.batch_id)
        with self.assertRaises(ValueError):
            submit({**group, "rollouts": [group["rollouts"][0]] * 2})
        self.assertFalse(submit(group)["duplicate"])
        self.assertTrue(submit(group)["duplicate"])
        self.assertTrue(submit(dict(group, policy_version="base", perturbation_type="ad_popup"))["duplicate"])
        for wrong in ({"policy_version": "stale"}, {"perturbation_type": "other"}):
            with self.assertRaises(ValueError):
                submit({**group, **wrong})

        def judge(prompt, data):
            self.assertIn("Close ad", prompt)
            self.assertNotIn("perturbation_gt", data)
            if prompt.startswith(THOUGHT_PROMPT):
                return {"thought": 1}
            if prompt.startswith(ACTION_PROMPT):
                return {"action": -1 if "Still" in data["following_steps"][0] else 1}
            if len(data["steps"]) == 3:
                return {"recovery": {"source_step": 1, "recovery_step": 2, "confirmed_step": 3}}
            return {"recovery": None}

        with patch.object(train, "judge_rollout", partial(judge_rollout, judge=judge)):
            report = train.run(self.args)
        self.assertEqual(report["advantages"]["recovery_steps"], 1)
        self.assertEqual(report["spec"]["local_episode_weight"], 1.0)
        self.assertEqual(report["spec"]["omega"], 2.0)
        self.assertEqual(report["spec"]["recovery_weight"], 1.5)
        self.assertEqual(report["spec"]["recovery_roles"], ["thought", "action"])
        self.assertEqual(report["advantages"]["decision_steps"], 5)
        self.assertFalse(self.args.output_root.exists())
        actor = Mock()
        actor.train_one_batch.return_value = {"optimizer_steps": 1}
        self.args.prepare_only = False
        with patch.dict("sys.modules", {"uitars_gigpo.actor": actor}), patch.object(train, "judge_rollout") as repeat:
            report = train.run(self.args)
            self.assertEqual(train.run(self.args), report)
            self.assertNotIn("advantage_mode", report["spec"])
            with patch.object(self.args, "nokl", True, create=True):
                with self.assertRaisesRegex(ValueError, "different inputs or parameters"):
                    train.run(self.args)
            with patch.object(self.args, "shared_anchor", True, create=True):
                with self.assertRaisesRegex(ValueError, "different inputs or parameters"):
                    train.run(self.args)
            repeat.assert_not_called()
        actor.train_one_batch.assert_called_once()
        self.assertEqual(actor.train_one_batch.call_args.kwargs["normalization_tokens"],
                         report["advantages"]["training_tokens"])
        rows = actor.train_one_batch.call_args.args[0]
        self.assertEqual([s["completion_id"] for s in rows], ["a1", "a2", "a3", "b1", "b2"])
        recovery = rows[1]
        values = dict(zip(recovery["token_roles"], recovery["advantages"]))
        episode = .5 / (.5 + 1e-6)
        self.assertAlmostEqual(values["thought"], 1.0 * episode + 1.125)
        self.assertEqual(values["action"], values["thought"])
        for role, advantage in zip(rows[2]["token_roles"], rows[2]["advantages"]):
            self.assertAlmostEqual(advantage, 0. if role == "ignore" else 1.0 * episode)
        anchor = dict(zip(rows[0]["token_roles"], rows[0]["advantages"]))
        self.assertAlmostEqual(anchor["thought"], 1.0 * episode)
        self.assertAlmostEqual(anchor["action"], 1.0 * episode - 2.0 / (1 + 1e-6))
        self.assertEqual(recovery["loss_mask"][-1], 0)
        self.assertEqual(recovery["old_log_probs"], [-.5] * len(recovery["response_ids"]))
        self.assertTrue(Path(recovery["images"][0]).is_file())

    def test_legacy_checkpoint_implies_full_episode_weight(self):
        self.args.omega, self.args.recovery_weight = .3, .1
        self.args.local_episode_weight = .4
        meta = dict(task_ids=["timer"], batch_id="b00001", policy_version="base",
                    perturbation_type="ad_popup", status="ready", group_size=2)
        group = dict(task_id="timer", policy_version="base", perturbation_type="ad_popup",
                     rollouts=[dict(completion_ids=["a1"]), dict(completion_ids=["b1"])])
        with patch.object(train, "get_batch", return_value=(meta, [group])), patch.object(train, "mark_trained"):
            with patch.object(train, "prepare_recorded", return_value=([], dict(decision_steps=0, training_tokens=0))):
                legacy = train.run(self.args)
            del legacy["spec"]["local_episode_weight"]
            dest = self.args.output_root / "policy-b00001"
            dest.mkdir(parents=True)
            (dest / "batch.json").write_text(json.dumps(legacy))
            self.args.prepare_only = False
            with self.assertRaisesRegex(ValueError, "different inputs or parameters"):
                train.run(self.args)
            self.args.local_episode_weight = 1.
            self.assertEqual(train.run(self.args), legacy)
            # A checkpoint from the Thought-only rule cannot represent a new update on both roles.
            del legacy["spec"]["recovery_roles"]
            (dest / "batch.json").write_text(json.dumps(legacy))
            with self.assertRaisesRegex(ValueError, "different inputs or parameters"):
                train.run(self.args)

    def test_stale_policy_and_logit_warp_rejected_before_forward(self):
        for bad in ({"model": "stale"}, {"temperature": .8}, {"top_p": .9}, {"stream": True}):
            with self.assertRaises(ValueError):
                recording.forward_chat({**self.request, **bad}, "base", "", self.args.media_root)

    @unittest.skipUnless((GUI_OWL.path / "tokenizer.json").exists(), "requires GUI-Owl tokenizer")
    def test_owl_bridge_legacy_alias_and_native_name(self):
        db = self.args.db.with_name("owl.sqlite3")
        bridge.initialize(db, {"ad_popup": ["timer"]}, group_size=2, backbone=GUI_OWL)
        meta = bridge.open_batch(db, "base")
        native = "gui-owl-1.5-8b-instruct--base"
        self.assertEqual(meta["model"], native)
        text = "Thought: 关闭广告。\nAction: click(3,4)"
        tok = recording._tokenizer(GUI_OWL.path)
        ids = tok.encode(text).ids + [tok.token_to_id("<|im_end|>")]
        choice = {"message": {"content": text}, "token_ids": ids,
                  "logprobs": {"content": [{"logprob": -.7} for _ in ids]}}
        for i, name in enumerate([self.request["model"], native]):
            reply = {"id": f"owl-{i}", "model": native, "prompt_token_ids": [1, 151655, 2], "choices": [choice]}
            with patch("urllib.request.build_opener") as opener:
                opener.return_value.open.return_value = io.BytesIO(json.dumps(reply).encode())
                result = bridge.record_chat(db, {**self.request, "model": name}, "http://localhost/chat",
                                            self.args.media_root)
                self.assertEqual(json.loads(opener.return_value.open.call_args.args[0].data)["model"], native)
                self.assertEqual(result["model"], name)
        with self.assertRaisesRegex(ValueError, "active policy"):
            bridge.record_chat(db, {**self.request, "model": "ui-tars-1.5-7b--policy-b00001"}, "", self.args.media_root)
        group = dict(task_id="timer", rollouts=[
            dict(rollout_id=str(i), reward=i, anchor=1, completion_ids=[f"owl-{i}"]) for i in range(2)])
        bridge.put_group(db, "b00001", group)
        replay = bridge.load_replays(db, "b00001", group)["owl-0"]
        self.assertEqual(replay["response_ids"], ids)
        self.assertEqual(set(replay["token_roles"]), {"ignore", "thought", "action"})
        self.args.db = db
        with self.assertRaisesRegex(ValueError, "Queue expects"):
            train.run(self.args)

    @unittest.skipUnless((GUI_OWL.path / "tokenizer.json").exists(), "requires GUI-Owl tokenizer")
    def test_owl_intent_tool_replay_and_recovery(self):
        self.args.base_model = GUI_OWL.path
        self.args.db = db = self.args.db.with_name("owl-native.sqlite3")
        self.args.judge_images = "last"
        self.request["model"] = GUI_OWL.served_name("base")
        bridge.initialize(db, {"ad_popup": ["timer"]}, group_size=2, backbone=GUI_OWL)
        meta = bridge.open_batch(db, "base")

        def step(intent, x):
            call = {"name": "mobile_use", "arguments": {"action": "click", "coordinate": [x, 617]}}
            return f"Action: {intent}\n<tool_call>\n{json.dumps(call)}\n</tool_call>"

        intent = 'Click on the "Close ad" button to dismiss the advertisement.'
        a = [step(intent, 506), step("The ad is still here. Try its close button.", 304),
             step("Click the Timer tab.", 506)]
        b = [step("Open the offer.", 304), a[2]]
        # Simulate an old live recorder that has already tagged every token as action.
        with patch.object(recording, "response_roles", side_effect=lambda ids, *_: ["action"] * len(ids)):
            self.capture("a1", a[0])
        for cid, text in [("a2", a[1]), ("a3", a[2]), ("b1", b[0]), ("b2", b[1])]:
            self.capture(cid, text)
        group = dict(task_id="timer", rollouts=[
            dict(rollout_id="a", reward=0, anchor=1, completion_ids=["a1", "a2", "a3"]),
            dict(rollout_id="b", reward=0, anchor=1, completion_ids=["b1", "b2"])])
        bridge.put_group(db, "b00001", group)
        _, groups = bridge.get_batch(db, "b00001")

        def judge(prompt, payload, *, screenshots):
            self.assertIn("mobile_use", prompt)
            if "anchor_thought" in payload:
                self.assertIn(payload["anchor_thought"], [intent, "Open the offer."])
                self.assertEqual(len(screenshots), 1)
                return {"thought": 1 if payload["anchor_thought"] == intent else -1}
            if "anchor_step" in payload:
                self.assertTrue(payload["anchor_step"].startswith("<tool_call>"))
                self.assertNotIn(intent, payload["anchor_step"])
                self.assertEqual(len(screenshots), 2)
                return {"action": -1 if "[506, 617]" in payload["anchor_step"] else 1}
            self.assertEqual(payload["steps"], a)
            self.assertEqual(len(screenshots), 3)
            return {"recovery": {"source_step": 1, "recovery_step": 2, "confirmed_step": 3}}

        with patch.object(train, "judge_rollout", partial(judge_rollout, judge=judge)):
            rows, stats = train.prepare_recorded(self.args, meta, groups)
        self.assertEqual(stats["scored_anchor_steps"], {"thought": 2, "action": 2})
        self.assertEqual(stats["recovery_steps"], 1)
        tok = recording._tokenizer(GUI_OWL.path)
        row = rows[0]
        roles, ids = row["token_roles"], row["response_ids"]
        self.assertEqual(ids[:-1], tok.encode(a[0]).ids)
        self.assertEqual(roles[-1], "ignore")
        self.assertEqual(roles[:ids.index(151657)], ["thought"] * ids.index(151657))
        self.assertTrue(all(r == "action" for r in roles[ids.index(151657):-1]))
        self.assertGreater(row["advantages"][0], 0)
        self.assertLess(row["advantages"][ids.index(151657)], 0)
        self.assertEqual(row["old_log_probs"], [-.5] * len(ids))
        for role, value in zip(rows[1]["token_roles"], rows[1]["advantages"], strict=True):
            self.assertAlmostEqual(value, 0 if role == "ignore" else 1.125)
        with bridge.transaction(db) as con:
            raw = con.execute("SELECT replay FROM decisions WHERE completion_id='a1'").fetchone()[0]
            self.assertEqual(set(json.loads(raw)["token_roles"]), {"action"})

        # Same recordings and cached judgments, shared signal only on the anchor response.
        self.args.shared_anchor = True
        with patch.object(train, "judge_rollout") as repeat:
            shared, shared_stats = train.prepare_recorded(self.args, meta, groups)
            self.assertEqual(shared_stats["training_tokens"], stats["training_tokens"])
            self.assertEqual(shared_stats["recovery_segments"], stats["recovery_segments"])
            self.assertEqual(shared_stats["scored_anchor_steps"]["pert"], 2)
            self.assertAlmostEqual(shared_stats["anchor_moments"]["pert"]["std"], .4)
            self.assertEqual(shared[1:3], rows[1:3])
            self.assertEqual(shared[4], rows[4])
            for idx, sign in ((0, 1), (3, -1)):
                self.assertEqual(shared[idx]["loss_mask"], rows[idx]["loss_mask"])
                expected = sign * 2.0 * .4 / (.4 + 1e-6)
                for val, active in zip(shared[idx]["advantages"], shared[idx]["loss_mask"], strict=True):
                    self.assertAlmostEqual(val, expected if active else 0.)
            spec = train.run(self.args)["spec"]
            repeat.assert_not_called()
        self.assertEqual(spec["advantage_mode"], "shared_anchor")
        self.assertEqual(spec["anchor_normalization"], "weighted_reward_by_perturbation_type")
        self.assertEqual(spec["anchor_thought_weight"], .7)
        self.assertEqual(spec["alpha_rec"], .75)
        self.assertEqual(spec["recovery_weight"], 1.5)

    def test_current_frames_only_and_visual_cache(self):
        self.args.judge_images = "last"
        images = []
        for n in range(5):
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (n * 30, 0, 0)).save(buf, "PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            images.append(url)
            self.request["messages"][0]["content"] = [
                {"type": "image_url", "image_url": {"url": images[0]}},
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "Set a timer."},
            ]
            self.capture(str(n), f"Thought: step {n}\nAction: back()")
        group = dict(task_id="timer", rollouts=[
            dict(rollout_id="a", reward=0, anchor=2, completion_ids=["1","2","3","4"]),
            dict(rollout_id="b", reward=0, anchor=1, completion_ids=["0"]),
        ])
        bridge.put_group(self.args.db, self.args.batch_id, group)
        def reply(**kwargs):
            data = json.loads(kwargs["messages"][1]["content"][0]["text"])
            if "anchor_thought" in data:
                answer = {"thought": 1 if data["anchor"] == 2 else -1}
            elif "following_steps" in data:
                answer = {"action": -1}
            else:
                answer = {"recovery": {"source_step": 2, "recovery_step": 3, "confirmed_step": 4}}
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=json.dumps(answer)))])

        client = Mock()
        create = client.chat.completions.create
        create.side_effect = reply
        with patch.dict(os.environ, JUDGE_MODEL="mock"), patch(
                "uitars_gigpo.advantages._judge_client", return_value=(client, "mock")):
            report = train.run(self.args)
            self.assertEqual(report["advantages"]["successful_trajectories"], 0)
            self.assertEqual(report["advantages"]["recovery_steps"], 1)
            self.assertEqual(report["advantages"]["recovery_candidates"], 1)
            self.assertEqual(report["advantages"]["replay_steps"], 5)
            self.assertEqual(report["advantages"]["skipped_zero_advantage_steps"], 0)
            self.assertEqual(report["advantages"]["replay_tokens"], report["advantages"]["training_tokens"])
            with patch.object(self.args, "nokl", True, create=True):
                no_kl = train.run(self.args)
            self.assertFalse(no_kl["spec"]["use_kl_loss"])
            self.assertEqual(no_kl["spec"]["kl_loss_coef"], 0.)
            self.assertIsNone(no_kl["spec"]["kl_reference"])
            self.assertEqual(no_kl["advantages"]["replay_steps"], 3)
            self.assertEqual(no_kl["advantages"]["tokens_by_group"], report["advantages"]["tokens_by_group"])
            self.assertEqual(report["advantages"]["scored_anchor_steps"], {"thought": 2, "action": 1})
            self.assertEqual(report["spec"]["visual_judge"]["image_position"], "last")
            self.assertEqual(report["spec"]["visual_judge"]["version"], 3)
            self.assertEqual(train.run(self.args), report)
            with patch("uitars_gigpo.advantages.THOUGHT_PROMPT", "Changed prompt"):
                with self.assertRaisesRegex(ValueError, "already has scores"):
                    train.run(self.args)
            for mode in ("first", None):
                self.args.judge_images = mode
                with self.assertRaisesRegex(ValueError, "already has scores"):
                    train.run(self.args)
            self.assertEqual(create.call_count, 4)
        for call in create.call_args_list:
            self.assertNotIn("temperature", call.kwargs)
            content = call.kwargs["messages"][1]["content"]
            data = json.loads(content[0]["text"])
            if "steps" in data:
                wanted = [1, 2, 3, 4]
                self.assertEqual(data["steps"], [f"Thought: step {i}\nAction: back()" for i in range(1, 5)])
            elif "following_steps" in data:
                wanted = [2, 3]
            else:
                wanted = [2] if data["anchor"] == 2 else [0]
            self.assertEqual([p["image_url"]["url"] for p in content if p["type"] == "image_url"],
                             [images[i] for i in wanted])
            self.assertNotIn("reward", content[0]["text"])
            self.assertNotIn("completion_ids", content[0]["text"])
            self.assertNotIn(str(self.args.media_root), str(content))

    def test_whole_rollout_and_recovery_gate(self):
        steps = ["Thought: still there\nAction: back()"] * 13
        frames = {str(i): f"{i}.png" for i in range(1, len(steps) + 1)}
        rollout = dict(anchor=5, steps=steps, completion_ids=list(frames), reward=1)
        calls = []
        def judge(prompt, data, *, screenshots):
            calls.append([n for n, _ in screenshots])
            if "anchor_thought" in data:
                return {"thought": 1}
            if "following_steps" in data:
                return {"action": -1}
            self.assertEqual(data["steps"], steps)
            return {"recovery": {"source_step": 5, "recovery_step": 8, "confirmed_step": 9}}

        run = partial(judge_group, {"rollouts": [rollout]}, group_size=1, screens_by_id=frames)
        for reward in (0, 1):
            with self.subTest(action=-1, reward=reward):
                rollout["reward"] = reward
                calls.clear()
                result = run(judge=judge)["rollouts"][0]
                self.assertEqual(calls, [[5], [5, 6], list(range(1, 14))])
                self.assertEqual(result["recovery"]["recovery_step"], 8)
            with self.subTest(action=1, reward=reward):
                rollout["reward"] = reward
                judge_stub = Mock(side_effect=[{"thought": -1}, {"action": 1}])
                result = run(judge=judge_stub)["rollouts"][0]
                self.assertEqual(result["anchor_scores"]["action"], 1)
                self.assertIsNone(result["recovery"])
                self.assertEqual(judge_stub.call_count, 2)

        # An explicit abstention is retried before excluding this channel.
        abstain = Mock(side_effect=[{"thought": 1}] + [{"action": None}] * 3)
        with self.assertLogs("uitars_gigpo.advantages", level="WARNING"):
            result = run(judge=abstain)["rollouts"][0]
        self.assertEqual(result["anchor_scores"], {"thought": 1, "action": None})
        self.assertIsNone(result["recovery"])
        self.assertEqual(abstain.call_count, 4)

    def test_action_only_box_tokens_and_eos(self):
        ids = [2512, 25, 4205, 10639, 10194, 1131, 151648, 7, 23, 22, 11, 21, 22, 8, 151649, 863, 151645]
        roles = recording.response_roles(ids, "Action: click(start_box='(87,67)')")
        self.assertEqual(roles, ["action"] * 16 + ["ignore"])
