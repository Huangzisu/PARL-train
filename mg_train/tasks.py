"""Render one concrete instance per train template using real MobileGym setup."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
from bench_env.config import RunnerConfig
from bench_env.env import EnvPool
from bench_env.runner.base import Controller
from bench_env.splits import base_task_id, normalize_spec, resolve_split
from bench_env.task.registry import TaskRegistry, load_tasks
from parl.uitars_gigpo.fixed_plan import read_plan

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "parl/tasks_sub.json"
URL = "https://127.0.0.1:" + os.getenv("MG_WEB_PORT", "4180")
REG = TaskRegistry()
CFG = RunnerConfig(agent="gui_owl", model_name="gui-owl", eval_mode="grounded")


def pool(n):
    return EnvPool(URL, n=n, isolation="contexts", num_browsers=(n + 7) // 8,
                   verbose=False, delay_after_action=0.6, device_scale_factor=2,
                   physical_size=(720, 1600))


def templates():
    train = resolve_split(normalize_spec("train"))
    assert len(train) == 160 and train.isdisjoint(resolve_split(normalize_spec("test")))
    tasks = load_tasks(suite=None, registry=REG, sample_n=1, seed=42)
    chosen = {t.id: t for t in tasks if base_task_id(t.id) in train}
    assert set(chosen) == set(train)
    return chosen


def catalog():
    data = read_plan().tasks
    train = resolve_split(normalize_spec("train"))
    if set(data) != set(train) or not set(data).isdisjoint(resolve_split(normalize_spec("test"))):
        raise ValueError("Expected one instance of every MobileGym train task")
    return data


class PlanClock:
    """Set the plan's calendar date after every reset, before warming app stores."""
    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    async def reset(self, *args, **kwargs):
        await self.env.reset(*args, **kwargs)
        await self.env.page.evaluate(
            "() => window.__SIM_TIME__.setSimulatedTime('2026-12-29T12:00:00', true)")


async def setup(env, row, *, verified=False):
    # The registry constructor pins sampled parameters but still runs _prepare and _post_sample.
    t = REG.create_task(row["task_id"], _seed=row["task_seed"], **row["params"])
    initial, params = await Controller.setup(PlanClock(env) if verified else env, t, eval_mode="grounded")
    if (t.id != row["task_id"] or t.description != row["task_desc"] or list(t.apps) != row["apps"]
            or CFG.get_max_steps(t) != row["max_steps"] or t.difficulty != row["difficulty"]
            or bool(getattr(t, "answer_fields", None)) != row["answer_sheet"]
            or json.loads(json.dumps(params)) != row["params"]):
        raise RuntimeError(f"Task drift {t.id}: {t.description!r}, {params!r}")
    return t, initial


async def render(args):
    if not (ROOT / "mobilegym-data").is_dir():
        raise RuntimeError("Install the official mobilegym-data release first")
    dest = TASKS
    if dest.exists() and not args.check:
        raise FileExistsError("Manifest is frozen. Use --check to replay it.")
    data = catalog() if args.check else {}
    chosen = data if args.check else templates()
    queue = iter(sorted(chosen))
    output = {}
    errors = {}
    async with pool(args.workers) as envs:
        async def worker(env):
            for key in queue:
                for attempt in range(3):
                    try:
                        if args.check:
                            await setup(env, data[key], verified=args.verified)
                            row = data[key]
                        else:
                            task = REG.create_task(key, _seed=chosen[key]._seed)
                            obs, params = await Controller.setup(env, task, eval_mode="grounded")
                            if not task.description.strip() or not obs.state:
                                raise ValueError("Missing description or state")
                            row = dict(task_id=key, task_seed=task._seed, params=params,
                                       task_desc=task.description, difficulty=task.difficulty,
                                       apps=list(task.apps), answer_sheet=bool(getattr(task, "answer_fields", None)),
                                       max_steps=CFG.get_max_steps(task))
                            row = json.loads(json.dumps(row, ensure_ascii=False, allow_nan=False))
                        output[key] = row
                        print(len(output), key, row["max_steps"], flush=True)
                        break
                    except Exception as exc:
                        print("Retry", key, repr(exc), flush=True)
                        if attempt == 2:
                            errors[key] = str(exc)
        await asyncio.gather(*(worker(env) for env in envs))
    rows = [output[k] for k in sorted(output)]
    if errors:
        raise RuntimeError(errors)
    if not args.check:
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, dest)
    print(len(rows), "budgets", Counter(r["max_steps"] for r in rows),
          "answer sheets", sum(r["answer_sheet"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verified", action="store_true", help="Check the pinned training calendar")
    asyncio.run(render(p.parse_args()))
