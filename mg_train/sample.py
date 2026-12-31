"""Collect a single split batch for the live, version-checked training bridge."""
import argparse
import asyncio
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import aiohttp
from bench_env.agent.base import AgentConfig, AgentStepRecord
from bench_env.agent.gui_owl import GUIOwl15Agent
from bench_env.agent.uitars import UITarsAgent
from bench_env.env.base import Action, ActionType as A
from bench_env.runner.base import Evaluator

from parl.uitars_gigpo.state_gt import FIXED, generation_seed, material, scheduled, score_state
from .tasks import catalog, pool, setup
from .inject import Intervention


def agent_for(model, key, instruction, *, verified=False):
    config = AgentConfig(screen_size=(720, 1600))
    model_ref = SimpleNamespace(model=model)
    if key == "gui-owl":
        agent = GUIOwl15Agent(model_ref, config)
        agent.HISTORY_N = 1  # official history summaries plus exactly the current frame
    elif key == "ui-tars":
        from .verified_agent import VerifiedAgent
        agent = (VerifiedAgent if verified else UITarsAgent)(model_ref, config)
        agent.HISTORY_WINDOW_SIZE = 1
    else:
        raise ValueError(f"Unknown agent {key}")
    agent.reset(instruction)
    return agent


def messages(agent, obs):
    if isinstance(agent, GUIOwl15Agent):
        return agent.build_messages(obs)
    # Keep the official UI-TARS prompt, with the most recent textual actions and one current frame.
    history = "\n".join(f"Step {r.step_idx}: {r.llm_response.strip()}" for r in agent._history)
    prompt = agent.SYSTEM_PROMPT.replace("{language}", agent.language).replace("{instruction}", agent._task)
    if history:
        prompt += "\nPrevious actions:\n" + history
    return [{"role": "user", "content": [{"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": obs.image_data_url}}]}]


class Bridge:
    def __init__(self, session, port):
        self.session = session
        self.url = f"http://127.0.0.1:{port}/v1"

    async def request(self, path, payload=None):
        for attempt in range(5):
            try:
                async with self.session.request("POST" if payload else "GET", self.url + path,
                                                json=payload) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    problem = (await resp.text())[:350]
                    if resp.status < 500 and resp.status != 429:
                        raise ValueError(f"{path} HTTP {resp.status} {problem}")
                    raise OSError(f"HTTP {resp.status} {problem}")
            except (aiohttp.ClientError, OSError, TimeoutError) as exc:
                if attempt == 4:
                    raise
                print(f"Network retry {attempt+1} {path} {exc}", flush=True)
                await asyncio.sleep(2**attempt)

    async def infer(self, body):
        return await self.request("/chat/completions", body)


async def episode(env, api, meta, row, rid, variant, attempt, setup_gate, *, evaluation=False):
    task_id = row["task_id"]
    kind = meta["perturbation_type"]
    if evaluation:
        target = meta["eval_anchor"]  # None for the clean member of a held-out pair.
    else:
        target = scheduled(task_id, kind, rid) if attempt == 1 else 3
    # Never reuse a prefix, a model response or a forked snapshot. setup resets the simulator.
    verified = meta.get("reward_mode") == "verified"
    async with setup_gate:
        task, initial = await setup(env, row, verified=verified)
    agent = agent_for(meta["model"], meta["model_key"], row["task_desc"], verified=verified)
    v2 = meta.get("credit_version") == "verified_v2"
    perturb = Intervention(kind, variant, verified=verified, witness_origin=v2)
    invalid = []
    recovery_obs = None
    obs = initial
    ids = []
    stop = "MAX_STEPS"
    for t in range(1, row["max_steps"] + 1):
        if t == target:
            screen = await perturb.inject(env)
            if screen is not None:
                obs = screen
            elif not evaluation:
                return dict(reason="injection_unavailable", target=target, completion_ids=ids)
            elif perturb.trace is not None:
                raise RuntimeError("Inconsistent evaluation injection state")
        seed = generation_seed(meta["batch_id"], task_id, rid, attempt, t)
        reply = await api.infer(dict(model=meta["model"], messages=messages(agent, obs),
                                     seed=seed, temperature=1.0, top_p=1.0, max_tokens=512))
        ids.append(reply["id"])
        text = reply["choices"][0]["message"]["content"]
        try:
            action = agent.parse_response(text)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            action = Action(A.NOOP, {})
        if verified and action.action_type == A.NOOP:
            invalid.append(t)
        agent._history.append(AgentStepRecord(t, None, action, llm_response=text[:240] if meta["model_key"] == "gui-owl" else text[:380]))
        # Bound the text history for a 16k context, including UI-TARS' longer reasoning.
        agent._history = agent._history[-(16 if meta["model_key"] == "gui-owl" else 10):]
        result = await perturb.step(env, action, t)
        obs = result.observation
        if (verified and not evaluation and perturb.trace and not result.done
                and recovery_obs is None and target < t <= target + 2):
            from parl.uitars_gigpo.verified import return_step
            from parl.uitars_gigpo.credit import resolve
            returned = resolve(kind, perturb.trace).returned if v2 else return_step(kind, {"intervention": perturb.trace})
            if returned == t:
                recovery_obs = replace(obs, state=await env.get_state(required_apps=list(task.apps) or None))
        if result.done:
            stop = result.stop_reason.value
            break
    if perturb.trace is None and not evaluation:
        return dict(reason=stop, target=target, completion_ids=ids)
    final = replace(obs, state=await env.get_state(required_apps=list(task.apps) or None))
    extra = {}
    if verified:
        from .verdict import evaluate
        evidence = await evaluate(task, initial, final, env.agent_answer, perturb, stop, recovery_obs, v2=v2)
        passed = evidence["goal"] and evidence["clean"]
        extra.update(verdict=evidence, invalid_steps=invalid)
    else:
        judge = await Evaluator(judge_mode="state", eval_mode="grounded").evaluate(
            task, initial, final, SimpleNamespace(agent_answer=env.agent_answer))
        if judge.judge_error:
            raise RuntimeError(f"{task_id} state judge failed: {judge.judge_error}")
        passed = bool(judge.passed)
    roll = dict(rollout_id=rid, anchor=target, attempt=attempt, completion_ids=ids,
                reward=int(stop == "COMPLETE" and passed), passed=passed, **extra,
                stop_reason=stop, intervention=perturb.trace)
    if perturb.trace is not None:
        score_state(kind, roll)
    return roll


async def collect(api, meta, progress, concurrency=64):
    if meta["status"] != "collecting" or meta["group_size"] != 8 or len(meta["task_ids"]) != 8:
        raise ValueError(f"Expected an open 8x8 batch, received {meta}")
    start = time.monotonic()
    tasks = catalog()
    uid, kind = meta["batch_id"], meta["perturbation_type"]
    if (meta.get("input_fingerprint") != FIXED.fingerprint or
            FIXED.batches[uid] != (kind, meta["task_ids"])):
        raise ValueError("Refusing a batch that differs from the fixed training inputs")
    group_tasks = meta["missing_task_ids"]
    if meta.get("reward_mode") == "verified":
        progress = progress / "verified"
    progress = progress / uid
    progress.mkdir(parents=True, exist_ok=True)
    print(uid, meta["model"], kind, len(group_tasks), "missing groups", flush=True)
    n = min(len(group_tasks)*8, concurrency)
    async with pool(n) as envs:
        if len(envs) != n or any(e.page is None for e in envs):
            raise RuntimeError("Not all browser contexts started")
        # Bound expensive app startup independently of the 64 outstanding model calls.
        setup_gate = asyncio.Semaphore(16)
        available = asyncio.Queue()
        for env in envs:
            available.put_nowait(env)

        async def rollout(key, rid, variant):
            cache_key = [meta["model"], uid, key, kind, rid, tasks[key], variant]
            if meta.get("credit_version"):
                cache_key.append(meta["credit_version"])
            key_digest = hashlib.sha256(json.dumps(cache_key, sort_keys=True).encode()).hexdigest()
            path = progress / (key_digest + ".json")
            if path.exists():
                return json.loads(path.read_text())
            env = await available.get()
            try:
                missed = path.with_suffix(".missed")
                history = json.loads(missed.read_text()) if missed.exists() else []
                while True:
                    # A miss advances the same deterministic seed sequence as a resume.
                    attempt = len(history) + 1
                    roll = await episode(env, api, meta, tasks[key], rid, variant, attempt, setup_gate)
                    # Always keep the first triggered trajectory, regardless of reward.
                    if "intervention" in roll:
                        roll["missed_attempts"] = history
                        tmp = path.with_suffix(".tmp")
                        tmp.write_text(json.dumps(roll, ensure_ascii=False, allow_nan=False))
                        os.replace(tmp, path)
                        print(uid, key, rid, "anchor", roll["anchor"], "steps", len(roll["completion_ids"]),
                              "reward", roll["reward"], "attempt", attempt, flush=True)
                        return roll
                    if roll["reason"] not in ("COMPLETE", "ABORT", "injection_unavailable"):
                        raise RuntimeError(f"{key}/{rid} invalid missed anchor: {roll['reason']}")
                    pending = missed.with_suffix(".retry")
                    history.append(roll)
                    pending.write_text(json.dumps(history))
                    os.replace(pending, missed)
                    print(uid, key, rid, "missed anchor", attempt, roll["reason"], flush=True)
            finally:
                available.put_nowait(env)

        async def group(key):
            variant = material(key, kind)
            async with asyncio.TaskGroup() as work:
                jobs = [work.create_task(rollout(key, f"r{i:02d}", variant)) for i in range(1, 9)]
            schema = 3 if meta.get("credit_version") == "verified_v2" else 2 if meta.get("reward_mode") == "verified" else 1
            payload = dict(task_id=key, policy_version=meta["policy_version"], perturbation_type=kind,
                           mobilegym=dict(schema=schema, batch=uid, variant=variant),
                           rollouts=[j.result() for j in jobs])
            receipt = await api.request(f"/batches/{uid}/groups", payload)
            if not receipt.get("accepted"):
                raise RuntimeError(receipt)
            print(uid, key, "accepted", round(time.monotonic()-start, 1), flush=True)

        async with asyncio.TaskGroup() as work:
            for key in group_tasks:
                work.create_task(group(key))


async def run(args):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=330),
                                     connector=aiohttp.TCPConnector(limit=80)) as session:
        api = Bridge(session, args.port)
        meta = await api.request("/batch")
        if meta.get("batch_id") != args.batch:
            raise ValueError("Stale batch")
        await collect(api, meta, args.progress, args.concurrency)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--progress", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=64, choices=range(1,65))
    asyncio.run(run(parser.parse_args()))
