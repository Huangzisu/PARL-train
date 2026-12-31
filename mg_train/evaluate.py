"""Paired clean/intervention evaluation on the disjoint test split, without a training bridge."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
from statistics import fmean

import aiohttp
from bench_env.splits import resolve_split
from bench_env.runner.base import Controller
from parl.uitars_gigpo.state_gt import SPEC, FIXED
from .sample import Bridge, episode
from .tasks import CFG, REG, PlanClock, pool


def assignments():
    tasks = sorted(resolve_split("test"))
    assert not set(tasks).intersection(FIXED.tasks)
    rng = random.Random(42)
    rng.shuffle(tasks)
    kinds = SPEC["perturbations_list"]
    for index, key in enumerate(tasks):
        kind = kinds[index % len(kinds)]
        yield dict(task_id=key, task_seed=rng.randrange(2**31), kind=kind,
                   variant=rng.randrange(len(SPEC["types"][kind]["variants"])), anchor=rng.randint(2, 5))


async def freeze(env, assignment):
    task = REG.create_task(assignment["task_id"], _seed=assignment["task_seed"])
    _, params = await Controller.setup(PlanClock(env), task, eval_mode="grounded")
    return dict(**assignment, params=params, task_desc=task.description, apps=list(task.apps),
                answer_sheet=bool(getattr(task, "answer_fields", None)), difficulty=task.difficulty,
                max_steps=CFG.get_max_steps(task))


async def pair(env, api, row, model, gate):
    trials = {}
    for condition, anchor in (("clean", None), ("intervention", row["anchor"])):
        meta = dict(model=model, model_key="ui-tars", batch_id="heldout-s42", reward_mode="verified",
                    eval_anchor=anchor, perturbation_type=row["kind"])
        r = await episode(env, api, meta, row, "r01", row["variant"], 1, gate, evaluation=True)
        v = r["verdict"]
        trials[condition] = dict(success=r["reward"], raw_success=int(r["stop_reason"] == "COMPLETE"
                                 and v["goal"] and v["raw_clean"]), triggered=bool(r["intervention"]),
                                 dirty=not v["clean"], invalid=len(r["invalid_steps"]), steps=len(r["completion_ids"]))
    return dict(task_id=row["task_id"], kind=row["kind"], **trials)


async def run(args):
    plan = list(assignments())
    if args.limit:
        plan = plan[:args.limit]
    if args.freeze:
        target = args.manifest
    else:
        if not args.output or not args.model:
            raise ValueError("Pass --model and --output or use --freeze")
        target = args.output
        manifest = args.manifest.read_bytes()
        rows = json.loads(manifest)
        if len(rows) != len(plan) or any(any(row[k] != v for k, v in a.items()) for row, a in zip(rows, plan)):
            raise ValueError("Expected the exact fixed held-out plan (including --limit)")
        plan = rows
    if target.exists():
        raise FileExistsError(target)
    gate = asyncio.Semaphore(8)
    results = [None] * len(plan)
    queue = iter(enumerate(plan))
    async with pool(min(len(plan), args.workers)) as envs, aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=330)) as session:
        api = Bridge(session, args.port)
        if not args.freeze:
            models = await api.request("/models")
            if args.model not in {m["id"] for m in models["data"]}:
                raise ValueError("Wrong served checkpoint")
        async def work(env):
            for i, row in queue:
                results[i] = (await freeze(env, row) if args.freeze
                              else await pair(env, api, row, args.model, gate))
        async with asyncio.TaskGroup() as jobs:
            for env in envs:
                jobs.create_task(work(env))
    output = results
    if not args.freeze:
        summary = {f"{cond}/{metric}": fmean(r[cond][metric] for r in results)
                   for cond in ("clean", "intervention") for metric in results[0][cond]}
        output = dict(model=args.model, manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                      tasks=len(plan), summary=summary, pairs=results)
        print(json.dumps(summary))
    with target.open("x") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--model")
    p.add_argument("--port", type=int, default=18200)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=8, choices=range(1, 65))
    p.add_argument("--limit", type=int, choices=range(1, 257), help="Smoke-test subset only")
    asyncio.run(run(p.parse_args()))
