"""Sidecar: publish scalar metrics from committed policies only."""
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
import sqlite3
import time

import swanlab

ROOT = Path(__file__).resolve().parents[2]
NAME = os.environ["MG_RUN_NAME"]
if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", NAME):
    raise ValueError("Invalid run name")
RUN = ROOT / "parl/run" / NAME
STATE = RUN / ".tracking"


def metrics(report, step, timing):
    a, t = report["advantages"], report["actor"]
    row = {"progress/epoch": step / 20, "progress/batch": step,
           "progress/trajectories": step * 64, "train/lr": report["spec"]["learning_rate"],
           "rollout/mean_steps": a["decision_steps"] / a["trajectories"],
           "rollout/recovery_rate": a["recovery_steps"] / max(a["recovery_candidates"], 1),
           "rollout/resample_fraction": a["resampled_rollouts"] / a["trajectories"],
           "perf/decisions_per_second": a["replay_steps"] / max(t["replay_seconds"], 1e-6)}
    for key in ("success_rate", "successful_trajectories", "decision_steps", "anchor_steps",
                "recovery_steps", "recovery_candidates", "missed_attempts", "resampled_rollouts",
                "training_tokens", "replay_steps", "skipped_zero_advantage_steps", "replay_tokens"):
        row["rollout/" + key] = a[key]
    for key in ("policy_loss", "total_loss", "grad_norm_before_clip", "mean_abs_logprob_delta",
                "max_abs_logprob_delta", "kl_loss", "optimizer_steps", "peak_gpu_gib",
                "replay_seconds", "elapsed_seconds"):
        row["train/" + key] = t[key]
    for group, values in (("tokens", a["tokens_by_group"]), ("loss", t["policy_loss_by_group"]),
                          ("seconds", timing)):
        row.update({f"{group}/{k}": v for k, v in values.items()})
    for metric, values in a["anchor_moments"].items():
        for k in ("mean", "std"):
            row[f"reward/{metric}_{k}"] = values.get(k)
    if "verified" in a:
        row.update({"verified/" + name: value for name, value in a["verified"].items()})
        row["reward/legacy_pert_mean"] = row.pop("reward/pert_mean")
        row["reward/legacy_pert_std"] = row.pop("reward/pert_std")
        row["reward/pert_mean"] = a["verified"]["local_mean"]
        row["reward/pert_std"] = a["verified"]["local_std"]
    for key in ("steps_by_rank", "replay_seconds_by_rank", "peak_gpu_gib_by_rank", "context_tokens_by_rank"):
        for i, value in enumerate(t[key]):
            row[f"rank{i}/{key.removesuffix('_by_rank')}"] = value
    for kind, values in a["by_perturbation"].items():
        row["success_by_type/" + kind] = values["success_rate"]
    return {k: v for k, v in row.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def run():
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (STATE / "tracker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while not (RUN / "queue.sqlite3").is_file():
        time.sleep(5)
    settings = swanlab.Settings(interactive=False, api_key=os.environ["SWANLAB_API_KEY"],
        terminal={"proxy_type": "none"}, probe={"git": False, "runtime": False, "requirements": False,
                                               "monitor": True, "monitor_interval": 30})
    run_id = os.getenv("SWANLAB_RUN_ID") or "parl" + hashlib.sha256(NAME.encode()).hexdigest()[:16]
    experiment = swanlab.init(project=os.getenv("SWANLAB_PROJECT", "PARL-MobileGym"), name=NAME,
        id=run_id, resume="allow", public=False, settings=settings,
        mode="online", on_online_error="raise", log_dir=str(STATE / "logs"),
        config=dict(model="UI-TARS-1.5-7B", seed=42, steps=240, tasks_per_batch=8, rollouts_per_task=8,
                    lora_rank=16, lora_alpha=32, learning_rate=1e-5, judge=os.getenv("JUDGE_MODEL"),
                    dp=4 if os.getenv("MG_GPUS") == "4" else 1, tp=1, epoch_interval=20,
                    kl=False, shared_anchor=True, reward_mode=os.getenv("MG_REWARD_MODE", "verified"),
                    resident=int(os.getenv("MG_RESIDENT", 0)),
                    judge_pipeline=int(os.getenv("MG_PIPELINE_JUDGE", 0))))
    url = getattr(experiment, "url", None)
    if url:
        (STATE / "url").write_text(str(url))
    cursor = STATE / "step"
    step = int(cursor.read_text()) if cursor.exists() else 0
    while step < 240:
        with sqlite3.connect(f"file:{RUN}/queue.sqlite3?mode=ro", uri=True, timeout=30) as db:
            rows = db.execute("SELECT idx, batch_id, published FROM batches WHERE idx>? AND published IS NOT NULL ORDER BY idx", (step,)).fetchall()
        db.close()
        for idx, uid, version in rows:
            assert idx == step + 1 and version == "policy-" + uid
            path = RUN / "checkpoints" / version / "batch.json"
            report = json.loads(path.read_text())
            timer = RUN / "logs" / f"timing-{uid}.json"
            if idx > 1 and not timer.is_file() and time.time() - path.stat().st_mtime < 15:
                break
            row = metrics(report, idx, json.loads(timer.read_text()) if timer.is_file() else {})
            swanlab.log(row, step=idx)
            print(time.ctime(), "logged", idx, len(row), "metrics", flush=True)
            step = idx
            cursor.with_suffix(".tmp").write_text(str(step))
            cursor.with_suffix(".tmp").replace(cursor)
        if step < 240:
            time.sleep(10)
    swanlab.finish()


if __name__ == "__main__":
    run()
