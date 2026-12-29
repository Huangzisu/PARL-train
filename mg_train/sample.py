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


def agent_for(model, key, instruction):
    config = AgentConfig(screen_size=(720, 1600))
    model_ref = SimpleNamespace(model=model)
    if key == "gui-owl":
        agent = GUIOwl15Agent(model_ref, config)
        agent.HISTORY_N = 1  # official history summaries plus exactly the current frame
    elif key == "ui-tars":
        agent = UITarsAgent(model_ref, config)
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


async def episode(env, api, meta, row, rid, variant, attempt, setup_gate):
    task_id = row["task_id"]
    kind = meta["perturbation_type"]
    target = scheduled(task_id, kind, rid) if attempt == 1 else 3
    # Never reuse a prefix, a model response or a forked snapshot. setup resets the simulator.
    async with setup_gate:
        task, initial = await setup(env, row)
    agent = agent_for(meta["model"], meta["model_key"], row["task_desc"])
    perturb = Intervention(kind, variant)
    obs = initial
    ids = []
    stop = "MAX_STEPS"
    for t in range(1, row["max_steps"] + 1):
        if t == target:
            obs = await perturb.inject(env)
            if obs is None:
                return dict(reason="injection_unavailable", target=target, completion_ids=ids)
        seed = generation_seed(meta["batch_id"], task_id, rid, attempt, t)
        reply = await api.infer(dict(model=meta["model"], messages=messages(agent, obs),
                                     seed=seed, temperature=1.0, top_p=1.0, max_tokens=512))
        ids.append(reply["id"])
        text = reply["choices"][0]["message"]["content"]
        try:
            action = agent.parse_response(text)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            action = Action(A.NOOP, {})
        agent._history.append(AgentStepRecord(t, None, action, llm_response=text[:240] if meta["model_key"] == "gui-owl" else text[:380]))
        # Bound the text history for a 16k context, including UI-TARS' longer reasoning.
        agent._history = agent._history[-(16 if meta["model_key"] == "gui-owl" else 10):]
        result = await perturb.step(env, action, t)
        obs = result.observation
        if result.done:
            stop = result.stop_reason.value
            break
    if perturb.trace is None:
        return dict(reason=stop, target=target, completion_ids=ids)
    final = replace(obs, state=await env.get_state(required_apps=list(task.apps) or None))
    judge = await Evaluator(judge_mode="state", eval_mode="grounded").evaluate(
        task, initial, final, SimpleNamespace(agent_answer=env.agent_answer))
    if judge.judge_error:
        raise RuntimeError(f"{task_id} state judge failed: {judge.judge_error}")
    roll = dict(rollout_id=rid, anchor=target, attempt=attempt, completion_ids=ids,
                reward=int(stop == "COMPLETE" and judge.passed), passed=bool(judge.passed),
                stop_reason=stop, intervention=perturb.trace)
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
            key_digest = hashlib.sha256(json.dumps([meta["model"], uid, key, kind, rid, tasks[key], variant],
                                                    sort_keys=True).encode()).hexdigest()
            path = progress / (key_digest + ".json")
            if path.exists():
                return json.loads(path.read_text())
            env = await available.get()
            try:
                missed = path.with_suffix(".missed")
                history = json.loads(missed.read_text()) if missed.exists() else []
                start_attempt = len(history) + 1
                for attempt in range(start_attempt, start_attempt + 5):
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
                    pending = missed.with_suffix(".retry")
                    history.append(roll)
                    pending.write_text(json.dumps(history))
                    os.replace(pending, missed)
                    print(uid, key, rid, "missed anchor", attempt, roll["reason"], flush=True)
                raise RuntimeError(f"{key}/{rid} missed 5 times. No unperturbed rollout submitted.")
            finally:
                available.put_nowait(env)

        async def group(key):
            variant = material(key, kind)
            async with asyncio.TaskGroup() as work:
                jobs = [work.create_task(rollout(key, f"r{i:02d}", variant)) for i in range(1, 9)]
            payload = dict(task_id=key, policy_version=meta["policy_version"], perturbation_type=kind,
                           mobilegym=dict(schema=1, batch=uid, variant=variant),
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
