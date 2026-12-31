"""Opt-in real-model burst. Temporary DB, no production queue, no judge or training."""
import asyncio
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import threading
import time

from aiohttp import ClientSession, ClientTimeout
from parl.uitars_gigpo import bridge, online, recording
from parl.uitars_gigpo.models import BACKBONES
from .inject import Intervention
from .tasks import catalog, pool, setup, ROOT
from .sample import agent_for, messages, Bridge
from parl.uitars_gigpo.state_gt import material


async def inputs(meta, n):
    data = catalog()
    kind = meta["perturbation_type"]
    async with pool(n) as envs:
        async def one(i):
            key = meta["task_ids"][i//8]
            task, obs = await setup(envs[i], data[key])
            if i % 2:
                obs = await Intervention(kind, material(key,kind)).inject(envs[i])
                if obs is None:
                    raise RuntimeError("Failed to render probe")
            agent = agent_for(meta["model"], meta["model_key"], task.description)
            return dict(model=meta["model"], messages=messages(agent, obs), max_tokens=512, seed=100+i)
        return await asyncio.gather(*(one(i) for i in range(n)))


async def burst(port, bodies):
    async with ClientSession(timeout=ClientTimeout(total=330)) as session:
        api = Bridge(session, port)
        async def time_one(body):
            begin = time.monotonic()
            async with session.post(api.url + "/chat/completions", json=body) as resp:
                if resp.status != 200:
                    raise RuntimeError((await resp.text())[:250])
                reply = await resp.json()
            return time.monotonic()-begin, reply["usage"]["completion_tokens"]
        start = time.monotonic()
        results = await asyncio.gather(*(time_one(b) for b in bodies), return_exceptions=True)
        elapsed = time.monotonic()-start
    ok = [r for r in results if not isinstance(r, BaseException)]
    times = sorted(r[0] for r in ok)
    summary = dict(requests=len(results), ok=len(ok), elapsed=elapsed,
                   errors=[str(e) for e in results if isinstance(e,BaseException)][:3])
    if times:
        summary.update(p50_s=statistics.median(times), p95_s=times[math.ceil(.95*len(times))-1],
                       completion_tokens_s=sum(r[1] for r in ok)/elapsed)
    return summary


def main():
    model = BACKBONES[os.getenv("MG_MODEL", "gui-owl")]
    devices = online.device_list(4 if online.learner_count() == 4 else 1)
    used = subprocess.check_output(["nvidia-smi","-i",devices,"--query-gpu=memory.used",
                                     "--format=csv,noheader,nounits"],text=True)
    if any(int(value) > 2048 for value in used.splitlines()):
        raise SystemExit(f"GPU(s) {devices} in use. Run when idle.")
    log = ROOT / ".local/logs"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        db = root / "queue.sqlite3"
        (root/"logs").symlink_to(log)
        bridge.initialize(db, list(catalog().values()), batch_size=8, schedule="split", backbone=model)
        meta = bridge.open_batch(db, "base")
        recording._tokenizer(model.path)
        print("Preparing 64 independent screens")
        bodies = asyncio.run(inputs(meta,64))
        with online.policy(root, 18300, "base", backbone=model):
            with bridge.create_server(db, "127.0.0.1", 0, "http://127.0.0.1:18300/v1/chat/completions",
                                      root/"media") as server:
                worker = threading.Thread(target=server.serve_forever,daemon=True)
                worker.start()
                try:
                    result = asyncio.run(burst(server.server_port, bodies))
                    print(json.dumps(result,indent=2))
                    (log/"probe64.json").write_text(json.dumps(result,indent=2))
                    if result["ok"] != 64:
                        raise SystemExit(1)
                finally:
                    server.shutdown()
                    worker.join()


if __name__ == "__main__":
    main()
