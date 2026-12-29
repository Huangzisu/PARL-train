"""Exercise every material through real touchscreen coordinates and inspect the actual post-action state."""
import asyncio
from bench_env.env.base import Action
from .tasks import pool, ROOT
from .inject import Intervention
from parl.uitars_gigpo.state_gt import SPEC, DISMISS, CRASH, score_state


async def exercise_case(env, kind, detail, index=0):
    await env.reset(app_ids=["alipay"])
    await env.open_app("alipay", wait_stable=True)
    inject = Intervention(kind, index)
    shot = await inject.inject(env)
    assert shot, (kind, await env.get_route())
    if not detail:
        (ROOT / ".local" / f"{kind}.jpeg").write_bytes(shot.screenshot_bytes)
    async def tap(label):
        xy = await env.page.evaluate("s=>__parl.rect(s)", label)
        return Action.click(xy)
    if detail:
        action = await tap(next(iter(SPEC["types"][kind]["buttons"])))
    elif kind == CRASH:
        action = await tap("Close app")
    elif kind in DISMISS:
        action = await tap(DISMISS[kind])
    else:
        action = Action.back()
    await inject.step(env, action, 2)
    if detail:
        await inject.step(env, Action.back(), 3)
        await inject.step(env, Action.complete(), 4)
    roll = dict(anchor=2, intervention=inject.trace, completion_ids=["c"]*(4 if detail else 2))
    result = score_state(kind, roll)
    print(kind, index, result, flush=True)
    assert result[0] == (-1 if detail else 1), inject.trace
    assert bool(result[2]) == detail, inject.trace


async def main():
    cases = [(kind, False, i) for kind, spec in SPEC["types"].items() for i in range(len(spec["variants"]))]
    cases += [(kind, True, 0) for kind in SPEC["types"] if kind != CRASH]
    queue = iter(cases)
    async with pool(6) as envs:
        async def work(env):
            for case in queue:
                await exercise_case(env, *case)
        await asyncio.gather(*(work(e) for e in envs))
    print("PASS", len(cases))


if __name__ == "__main__":
    asyncio.run(main())
