"""Run the complete sampling, judging and training schedule from the durable queue."""

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from . import bridge
from .advantages import DEFAULT_LOCAL_EPISODE_WEIGHT, DEFAULT_OMEGA, DEFAULT_RECOVERY_WEIGHT
from .models import BACKBONES, UI_TARS, check_parent, processor_kwargs
from .objective import GROUP_WEIGHTS, NORMAL_KL_COEF, add_kl_argument
from .recording import MAX_CONTEXT


PROJECT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


def log(message):
    print(datetime.now().isoformat(timespec="seconds"), message, flush=True)


@contextmanager
def exclusive(root):
    with (root / "online.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another online runner owns {root}") from exc
        yield


@contextmanager
def child(command, env, logfile):
    """Own only the process group this runner created, including vLLM workers."""
    with logfile.open("a") as stream:
        proc = subprocess.Popen(command, cwd=PROJECT, env=env, start_new_session=True,
                                stdout=stream, stderr=subprocess.STDOUT)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                except ProcessLookupError:
                    proc.wait()


def wait_policy(proc, port, version, logfile, timeout=900, *, backbone=UI_TARS):
    expected = backbone.served_name(version)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited ({proc.returncode}), see {logfile}")
        try:
            with opener.open(f"http://{HOST}:{port}/v1/models", timeout=4) as reply:
                models = json.load(reply)["data"]
        except (urllib.error.URLError, OSError):
            time.sleep(1)
            continue
        if not models or models[0]["id"] != expected or models[0].get("max_model_len") != MAX_CONTEXT:
            raise RuntimeError(f"Expected primary model {expected}, context {MAX_CONTEXT}. Check {logfile}")
        with opener.open(f"http://{HOST}:{port}/health", timeout=10) as health:
            if health.status != 200 or proc.poll() is not None:
                raise RuntimeError(f"Unhealthy vLLM service, see {logfile}")
        return
    raise TimeoutError(f"vLLM startup timed out, see {logfile}")


@contextmanager
def policy(root, port, version, *, backbone=UI_TARS):
    if version != "base":
        check_parent(root / "checkpoints" / version, backbone.path)
    logfile = root / "logs" / f"serve-{version}.log"
    env = backbone.child_env({k: v for k, v in os.environ.items() if not k.startswith("JUDGE_")})
    mm = processor_kwargs(backbone.model_type)
    env.update(SERVE_GPU="0", SERVE_PORT=str(port), CHECKPOINT_ROOT=str(root / "checkpoints"),
               POLICY_BASE_MODEL=str(backbone.path), POLICY_MODEL_NAME=backbone.name,
               POLICY_MM_KWARGS=json.dumps(mm) if mm else "")
    log(f"Loading {backbone.served_name(version)} on GPU 0. See {logfile}")
    with child(["bash", "scripts/serve_policy.sh", version], env, logfile) as proc:
        wait_policy(proc, port, version, logfile, backbone=backbone)
        yield proc


def update(root, uid, cache_merged, *, backbone=UI_TARS, shared_anchor=False, nokl=False):
    logfile = root / "logs" / f"train-{uid}.log"
    cmd = [sys.executable, "-u", "-m", "uitars_gigpo.train", "--batch-id", uid,
           "--db", str(root / "queue.sqlite3"), "--media-root", str(root / "media"),
           "--output-root", str(root / "checkpoints"), "--max-context", str(MAX_CONTEXT),
           "--judge-images", "last", "--world-size", "2", "--base-model", str(backbone.path)]
    if cache_merged:
        cmd.append("--cache-merged")
    if shared_anchor:
        cmd.append("--shared-anchor")
    if nokl:
        cmd.append("--nokl")
    log(f"{uid} ready. Judging once, then updating LoRA on GPUs 0 and 1. See {logfile}")
    env = {**backbone.child_env(os.environ), "CUDA_VISIBLE_DEVICES": "0,1", "HF_HUB_OFFLINE": "1",
           "OMP_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false"}
    with child(cmd, env, logfile) as proc:
        if proc.wait() != 0:
            raise RuntimeError(f"Trainer failed for {uid}. No new batch opened. See {logfile}")
    log(f"{uid} training processes exited. GPUs 0 and 1 released.")


def expire_exports(root, keep):
    """Never touch manual checkpoints, original weights, adapters, optimizer or media."""
    if keep == 0:
        return
    with bridge.transaction(root / "queue.sqlite3") as con:
        older = con.execute("SELECT batch_id, published FROM batches WHERE published IS NOT NULL "
                            "ORDER BY idx DESC LIMIT -1 OFFSET ?", (keep,)).fetchall()
    for uid, version in older:
        if not re.fullmatch(r"b[0-9]+", uid) or version != "policy-" + uid:
            continue
        checkpoint = root / "checkpoints" / version
        export = checkpoint / "merged"
        if not export.is_dir() or export.is_symlink() or checkpoint.is_symlink():
            continue
        required = ("batch.json", "optimizer.pt", "adapter/adapter_config.json",
                    "adapter/adapter_model.safetensors")
        if not all((checkpoint / name).is_file() for name in required):
            continue
        report = json.loads((checkpoint / "batch.json").read_text())
        if (report.get("merged_cache") is True and report["spec"]["batch_id"] == uid
                and report["spec"]["policy_version"] == version):
            log(f"Expiring intermediate serving copy {export}")
            shutil.rmtree(export)


def _at_policy_limit(state, stop_after):
    if not stop_after:
        return False
    published = state.get("batch_index", 0)
    if published and not state.get("published_version"):
        published -= 1
    return published >= stop_after


def drive(root, ready, *, port, keep, limit, stop_after=0, poll=2, backbone=UI_TARS, shared_anchor=False, nokl=False, sampler_port=None):
    """Only open a batch after checking the exact policy. Ready batches skip serving on resume."""
    db = root / "queue.sqlite3"
    count = 0
    while True:
        state = bridge.current(db)
        if state["status"] == "complete":
            log(f'All batches complete. Final policy {state["published_version"]}')
            return True
        if _at_policy_limit(state, stop_after):
            log(f"Reached policy-b{stop_after:05d}. Paused before serving another batch.")
            return False
        if limit and count >= limit:
            log(f"Paused after {count} update(s). Run again to continue.")
            return False
        if sampler_port and shutil.disk_usage(root).free < 30 * 1024**3:
            raise RuntimeError("Less than 30 GiB free. No files removed. Resume after freeing disk space.")
        if state["status"] != "ready":
            version = state.get("published_version") or state.get("policy_version") or "base"
            with policy(root, port, version, backbone=backbone) as proc:
                state = bridge.open_batch(db, version)
                uid = state["batch_id"]
                previous = None
                local = nullcontext(None)
                if sampler_port:
                    from .recording import _tokenizer
                    _tokenizer(backbone.path)  # avoid a cold tokenizer allocation per simultaneous request
                    log_path = root / "logs" / f"sample-{uid}.log"
                    env = {k: v for k, v in os.environ.items() if not k.startswith("JUDGE_")}
                    cmd = ["bash", "../mg_train/sample.sh", "--port", str(sampler_port),
                           "--batch", uid, "--progress", str(root / "sampling"),
                           "--concurrency", os.environ.get("MG_CONCURRENCY", "64")]
                    local = child(cmd, env, log_path)
                    log(f"Starting independent MobileGym rollouts. See {log_path}")
                ready.set()
                try:
                    with local as sampler:
                        while state["status"] == "collecting":
                            if sampler and sampler.poll() is not None:
                                state = bridge.current(db)
                                if state["status"] == "ready":
                                    break
                                raise RuntimeError(f"Sampling interrupted. Resume the same run. See {log_path}")
                            if proc.poll() is not None:
                                raise RuntimeError(f"vLLM exited during {uid}. Check run/logs/serve-{version}.log")
                            if previous != state["received"]:
                                previous = state["received"]
                                log(f'{uid} {state.get("perturbation_type", "mixed")} ({version}) '
                                    f'{previous}/{len(state["task_ids"])} groups received')
                            time.sleep(poll)
                            state = bridge.current(db)
                            if state["batch_id"] != uid or state["policy_version"] != version:
                                raise RuntimeError("Another process changed the active assignment")
                        if sampler:
                            sampler.wait(timeout=120)
                finally:
                    ready.clear()
        if state["status"] != "ready":
            raise RuntimeError(f'Unexpected queue state {state["status"]}')
        uid = state["batch_id"]
        final = state["batch_index"] == state["total_batches"]
        update(root, uid, cache_merged=bool(keep and not final), backbone=backbone,
               shared_anchor=shared_anchor, nokl=nokl)
        version = "policy-" + uid
        if bridge.current(db).get("published_version") != version:
            raise RuntimeError(f"Trainer did not commit {version}")
        report = json.loads((root / "checkpoints" / version / "batch.json").read_text())
        if report["actor"]["optimizer_steps"] != 1 or report["spec"]["parent_version"] != state["policy_version"]:
            raise RuntimeError(f"Unexpected update report for {version}")
        count += 1
        expire_exports(root, keep)
        log(f'{version} published. Success {report["advantages"]["success_rate"]:.2%}, '
            f'free disk {shutil.disk_usage(root).free / 2**30:.1f} GiB')


def run(args):
    backbone = BACKBONES[args.model]
    root = args.run_dir.resolve()
    root.mkdir(exist_ok=True, parents=True)
    db = root / "queue.sqlite3"
    with exclusive(root):
        if not db.exists() and any((root / "checkpoints").glob("policy-*/batch.json")):
            raise ValueError("Found checkpoints without their queue.sqlite3. Restore the queue or use a new --run-dir.")
        plan = bridge.initialize(db, json.loads((PROJECT / "tasks_sub.json").read_text()), group_size=8,
                                 backbone=backbone, schedule="split", batch_size=8)
        log(f'{backbone.name}: {plan["batches"]} {plan["schedule"]} batches scheduled in {db}')
        with bridge.transaction(db) as con:
            fingerprint = con.execute("SELECT fingerprint FROM config").fetchone()[0]
        log(f"Fixed MobileGym input fingerprint {fingerprint}")
        kl = "disabled (--nokl)" if args.nokl else f"{NORMAL_KL_COEF} vs frozen base"
        log(f"Updates use episode weight {DEFAULT_LOCAL_EPISODE_WEIGHT} on all steps, "
            f"omega={DEFAULT_OMEGA}, beta={DEFAULT_RECOVERY_WEIGHT}, PPO weights {GROUP_WEIGHTS}, ordinary-token KL {kl}")
        if args.shared_anchor:
            log("Shared anchor advantage enabled: normalize 0.7 R_thought + 0.3 R_action per perturbation type")
        state = bridge.current(db)
        if state["status"] == "complete":
            log("This queue is already complete.")
            return
        if _at_policy_limit(state, args.stop_after_policy):
            log(f"Already reached policy-b{args.stop_after_policy:05d}.")
            return
        for name in ("JUDGE_BASE_URL", "JUDGE_MODEL", "JUDGE_API_KEY"):
            if not os.environ.get(name):
                raise ValueError(f"Set {name} before starting online training")
        for name in ("logs", "media"):
            (root / name).mkdir(exist_ok=True)
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind((HOST, args.serve_port))
        ready = threading.Event()
        endpoint = f"http://{HOST}:{args.serve_port}/v1/chat/completions"
        with bridge.create_server(db, HOST, args.bridge_port, endpoint, root / "media", policy_ready=ready) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            log(f"Sampler endpoint http://{HOST}:{args.bridge_port}/v1/batch")
            try:
                complete = drive(root, ready, port=args.serve_port, keep=args.keep_merged,
                                 limit=args.max_batches, stop_after=args.stop_after_policy, backbone=backbone,
                                 shared_anchor=args.shared_anchor, nokl=args.nokl, sampler_port=args.bridge_port)
                if complete:
                    log("Reporting complete to the sampler for 60 seconds before closing the bridge.")
                    time.sleep(60)
            finally:
                server.shutdown()
                worker.join()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BACKBONES, default=UI_TARS.key,
                        help="ui-tars (default, UI-TARS-1.5-7B) or gui-owl (GUI-Owl-1.5-8B-Instruct)")
    parser.add_argument("--run-dir", type=Path,
                        help="Default: run/ for UI-TARS, run/gui-owl-1.5-8b-instruct/ for GUI-Owl")
    parser.add_argument("--serve-port", type=int, default=18200)
    parser.add_argument("--bridge-port", type=int, default=18211)
    parser.add_argument("--max-batches", type=int, default=0, help="Updates this invocation, 0 for all remaining")
    add_kl_argument(parser)
    parser.add_argument("--shared-anchor", action="store_true",
                        help="Normalize 0.7 * R_thought + 0.3 * R_action per perturbation type, then share across the anchor response")
    parser.add_argument("--stop-after-policy", type=int, default=0,
                        help="Absolute policy number to stop at, including previous runs (0 disables this limit)")
    parser.add_argument("--keep-merged", type=int, default=2, help="Keep N latest auto serving copies, 0 keeps all")
    args = parser.parse_args(argv)
    if args.run_dir is None:
        args.run_dir = PROJECT / "run"
        if args.model != UI_TARS.key:
            args.run_dir /= BACKBONES[args.model].name
    if min(args.keep_merged, args.max_batches, args.stop_after_policy) < 0 or args.serve_port == args.bridge_port:
        parser.error("Use nonnegative batch and retention counts, and distinct ports")
    return args


def main():
    args = parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        run(args)
    except KeyboardInterrupt:
        log("Stopped. Rerun the same command to resume from the queue.")
        sys.exit(130)


if __name__ == "__main__":
    main()
