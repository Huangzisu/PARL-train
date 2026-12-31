"""Local test only. Real browsers and bridge. Dummy completions and Thought labels. No GPU/API."""
import asyncio
from collections import Counter
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
from unittest.mock import patch

from aiohttp import web, ClientSession, ClientTimeout
from parl.uitars_gigpo import bridge, train, recording
from parl.uitars_gigpo.models import GUI_OWL, UI_TARS
from parl.uitars_gigpo.state_gt import SPEC, scheduled, generation_seed
from .sample import Bridge, collect
from .tasks import catalog, ROOT


def init(db, verified):
    data = catalog()
    params = dict(seed=42, schedule="split", group_size=8, batch_size=8, backbone=UI_TARS if verified else GUI_OWL,
                  reward_mode="verified" if verified else "legacy")
    plan = bridge.initialize(db, list(data.values()), **params)
    assert plan["batches"] == 240 and plan["task_conditions"] == 1920
    assert plan == bridge.initialize(db, list(data.values()), **params)
    with bridge.transaction(db) as con:
        batches = [(k,json.loads(t)) for k,t in con.execute("select kind,tasks from batches order by idx")]
    kinds = SPEC["perturbations_list"]
    assert Counter((k,t) for k,ts in batches for t in ts) == Counter((k,t) for k in kinds for t in data)
    for i in range(0, 240, 12):
        assert len({t for _,ids in batches[i:i+12] for t in ids}) == 96
    return bridge.open_batch(db, "base")


class Dummy:
    def __init__(self, meta):
        self.verified = meta["reward_mode"] == "verified"
        self.tokenizer = recording._tokenizer(UI_TARS.path if self.verified else GUI_OWL.path)
        self.barrier = asyncio.Event()
        self.active = self.peak = self.calls = 0
        self.inputs = {}
        for t in meta["task_ids"]:
            for i in range(1, 9):
                rid = f"r{i:02d}"
                for attempt in (1,2):
                    target = 3 if attempt == 2 else scheduled(t, meta["perturbation_type"], rid)
                    for step in range(1,14):
                        key = generation_seed(meta["batch_id"],t,rid,attempt,step)
                        self.inputs[key] = (i,attempt,step,target)

    async def handle(self, request):
        body = await request.json()
        i,attempt,step,target = self.inputs[body["seed"]]
        assert body["return_token_ids"] and body["logprobs"]
        assert body["messages"][-1]["content"][-1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.calls += 1
        uid = self.calls
        if self.active == 64:
            self.barrier.set()
        try:
            await asyncio.wait_for(self.barrier.wait(), 180)
            if (i == 1 and attempt == 1) or step > target + (i == 2):
                intent, args = "Finish", {"action":"terminate","status":"success"}
            elif step == target and i == 2:
                intent, args = "Tap the corner", {"action":"click","coordinate":[2,2]}
            elif step >= target:
                intent, args = "Dismiss the ad" if i != 2 else "The ad is still here. Use Back to dismiss it.", {"action":"system_button","button":"Back"}
            else:
                intent, args = "Check the screen", {"action":"key","text":"volume_up"}
            tool = json.dumps({"name":"mobile_use","arguments":args})
            text = f"Action: {intent}\n<tool_call>\n{tool}\n</tool_call>"
            if self.verified:
                action = {"terminate": "finished(content='')", "click": "click(start_box='（2，2）')",
                          "system_button": "press_back()", "key": "press_back()"}[args["action"]]
                text = f"Thought: {intent}\nAction: {action}"
            tokens = self.tokenizer.encode(text, add_special_tokens=False).ids
            return web.json_response(dict(id=f"mock-{uid}", model=body["model"], prompt_token_ids=[1,2,3],
                    choices=[dict(message=dict(content=text), token_ids=tokens,
                           logprobs=dict(content=[dict(logprob=-0.2)]*len(tokens)))]))
        finally:
            self.active -= 1


async def smoke(tmp, verified=False):
    started = time.monotonic()
    db = tmp/"queue.sqlite3"
    meta = init(db, verified)
    mock = Dummy(meta)
    app = web.Application(client_max_size=8*1024**2)
    app.router.add_post("/v1/chat/completions",mock.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0, backlog=256)
    await site.start()
    endpoint = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/chat/completions"
    with bridge.create_server(db, "127.0.0.1", 0, endpoint, tmp/"media") as server:
        worker = threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        try:
            async with ClientSession(timeout=ClientTimeout(total=320)) as session:
                api = Bridge(session, server.server_port)
                await collect(api, await api.request("/batch"), tmp/"staging")
        finally:
            server.shutdown()
            worker.join()
            await runner.cleanup()
    assert bridge.current(db)["status"] == "ready"
    assert mock.peak == 64
    checks = []
    semantic = []
    def label(prompt,payload,*,screenshots):
        assert len(screenshots) == 1 and "anchor_thought" in payload and "intervention" not in payload
        if "candidate_thought" in payload:
            assert screenshots[0][0] == payload["candidate_step"]
            semantic.append(1)
            return {"recovery": 1, "evidence":"stub"}
        checks.append(1)
        return {"thought": 1 if "Dismiss" in payload["anchor_thought"] else -1, "evidence":"stub"}
    args = SimpleNamespace(db=db, batch_id=meta["batch_id"], base_model=UI_TARS.path if verified else GUI_OWL.path, media_root=tmp/"media",
             max_context=16384, max_images=1, judge_images="last", output_root=tmp/"checkpoints",
             local_episode_weight=train.DEFAULT_LOCAL_EPISODE_WEIGHT, omega=train.DEFAULT_OMEGA,
             alpha_rec=train.RECOVERY_REWARD, recovery_weight=train.DEFAULT_RECOVERY_WEIGHT, epsilon=1e-6,
             shared_anchor=True, nokl=True, lr=1e-5, prepare_only=True)
    with patch.object(train, "judge_rollout", partial(train.judge_rollout, judge=label)):
        report = train.run(args)
        assert len(checks) == 64
        assert report == train.run(args) and len(checks) == 64 and len(semantic) == 8
    stats = report["advantages"]
    assert stats["anchor_steps"] == 64 and stats["recovery_steps"] == (0 if verified else 8), stats
    if verified:
        assert stats["verified"]["wrong_positive"] == 0
        assert stats["verified"]["first_correct"] == 56
        assert stats["verified"]["invalid_steps"] == 0
        assert report["spec"]["advantage_mode"] == "verified_v2"
        assert stats["verified"]["anchor_without_progress_positive"] == 0
    assert stats["decision_steps"] == mock.calls-8
    assert stats["missed_attempts"] == stats["resampled_rollouts"] == 8
    assert stats["successful_trajectories"] == 0  # all 64 triggered failures must still be kept
    assert stats["missed_by_reason"] == {"COMPLETE": 8}
    summary = dict(real_model=False, elapsed=round(time.monotonic()-started,1), peak=mock.peak,
                   mock_requests=mock.calls, retries=8, thought_calls=len(checks), recovery_intent_calls=len(semantic), **stats)
    name = "smoke-verified.json" if verified else "smoke-report.json"
    (ROOT/".local/logs"/name).write_text(json.dumps(summary,indent=2))
    print("PASS", {k:v for k,v in summary.items() if isinstance(v,(int,float))})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(smoke(Path(tmp), verified=args.verified))
