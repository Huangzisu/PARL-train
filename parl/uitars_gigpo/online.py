"""Run the complete sampling, judging and training schedule from the durable queue."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, ExitStack, redirect_stderr
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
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


def learner_count():
    count = int(os.environ.get("MG_GPUS", "2"))
    if count not in (2, 4):
        raise ValueError("MG_GPUS must be 2 or 4")
    return count


def device_list(count):
    return ",".join(map(str, range(count)))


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
def policy(root, port, version, *, backbone=UI_TARS, resident_env=None):
    if version != "base":
        check_parent(root / "checkpoints" / version, backbone.path)
    logfile = root / "logs" / f"serve-{version}.log"
    env = backbone.child_env({k: v for k, v in os.environ.items() if not k.startswith("JUDGE_")})
    if resident_env:
        env.update(resident_env)
    mm = processor_kwargs(backbone.model_type)
    serve_devices = device_list(4 if learner_count() == 4 else 1)
    env.update(SERVE_GPU=serve_devices, SERVE_PORT=str(port), CHECKPOINT_ROOT=str(root / "checkpoints"),
               POLICY_BASE_MODEL=str(backbone.path), POLICY_MODEL_NAME=backbone.name,
               POLICY_MM_KWARGS=json.dumps(mm) if mm else "")
    log(f"Loading {backbone.served_name(version)} on GPU(s) {serve_devices}. See {logfile}")
    with child(["bash", "scripts/serve_policy.sh", version], env, logfile) as proc:
        wait_policy(proc, port, version, logfile, backbone=backbone)
        yield proc


class ResidentPolicy:
    def __init__(self, stack, root, port):
        self.stack, self.root, self.port = stack, root, port
        self.proc = None
        self.token = secrets.token_hex(32)

    def select(self, version):
        if self.proc is None:
            receipts = self.stack.enter_context(tempfile.TemporaryDirectory(dir=self.root))
            env = dict(PARL_RECEIPTS=receipts, PARL_INSTALL_TOKEN=self.token)
            self.proc = self.stack.enter_context(policy(self.root, self.port, "base", resident_env=env))
        if version != "base":
            check_parent(self.root / "checkpoints" / version, UI_TARS.path)
            request = urllib.request.Request(
                f"http://{HOST}:{self.port}/parl/install", data=json.dumps({"version": version}).encode(),
                headers={"Content-Type": "application/json", "X-Parl-Token": self.token})
            start = time.monotonic()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=180) as response:
                if json.load(response)["model"] != UI_TARS.served_name(version):
                    raise RuntimeError("Unexpected policy installation response")
            wait_policy(self.proc, self.port, version, self.root / "logs/serve-base.log", timeout=15)
            log(f"{version} verified on all four replicas in {time.monotonic()-start:.2f}s")
        return nullcontext(self.proc)


def update(root, uid, cache_merged, *, backbone=UI_TARS, shared_anchor=False, nokl=False,
           learners=None, export=True):
    logfile = root / "logs" / f"train-{uid}.log"
    world_size = learner_count()
    devices = device_list(world_size)
    cmd = [sys.executable, "-u", "-m", "uitars_gigpo.train", "--batch-id", uid,
           "--db", str(root / "queue.sqlite3"), "--media-root", str(root / "media"),
           "--output-root", str(root / "checkpoints"), "--max-context", str(MAX_CONTEXT),
           "--judge-images", "last", "--world-size", str(world_size), "--base-model", str(backbone.path)]
    if cache_merged:
        cmd.append("--cache-merged")
    if shared_anchor:
        cmd.append("--shared-anchor")
    if nokl:
        cmd.append("--nokl")
    log(f"{uid} ready. Judging once, then updating LoRA on GPUs {devices}. See {logfile}")
    if learners is not None:
        from . import train
        args = train.parse_args(cmd[4:])
        with train.train_lock(args.db), logfile.open("a", buffering=1) as stream, redirect_stderr(stream):
            report = train.run(args, learners=learners, export=export)
            print(json.dumps(report, ensure_ascii=False), file=stream)
        return
    env = {**backbone.child_env(os.environ), "CUDA_VISIBLE_DEVICES": devices, "HF_HUB_OFFLINE": "1",
           "OMP_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false"}
    with child(cmd, env, logfile) as proc:
        if proc.wait() != 0:
            raise RuntimeError(f"Trainer failed for {uid}. No new batch opened. See {logfile}")
    log(f"{uid} training processes exited. GPUs {devices} released.")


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


def pre_judge(root, uid):
    from . import train
    db = root / "queue.sqlite3"
    with train.train_lock(db):
        meta, groups = bridge.get_batch(db, uid, allow_collecting=True)
        if not groups or meta["status"] == "trained":
            return
        args = argparse.Namespace(db=db, media_root=root / "media", max_context=MAX_CONTEXT,
                                  max_images=5, judge_images="last")
        # Keep all unfinished groups together so per-verdict fingerprints are
        # checked even after a partial outage. Only one writer owns this queue.
        profile = train.judge_profile("last", gui_owl=meta["model_key"] != UI_TARS.key)
        pending = [g for g in groups if not train.load_judgment(db, uid, g, profile=profile)]
        if pending:
            log(f"{uid} pre-judging {len(pending)} of {len(groups)} received groups")
            train.judge_recorded(args, meta, pending)


@contextmanager
def judge_pipeline(root, uid):
    if os.environ.get("MG_PIPELINE_JUDGE") != "1":
        yield lambda: None
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="prejudge") as pool:
        futures = []

        def submit():
            if futures and futures[-1].done():
                futures[-1].result()
            futures.append(pool.submit(pre_judge, root, uid))

        yield submit
        for job in futures:
            job.result()


def drive(root, ready, *, port, keep, limit, stop_after=0, poll=2, backbone=UI_TARS, shared_anchor=False, nokl=False, sampler_port=None):
    """Only open a batch after checking the exact policy. Ready batches skip serving on resume."""
    with ExitStack() as stack:
        resident = learners = None
        if os.getenv("MG_RESIDENT", "0") == "1":
            if learner_count() != 4 or backbone != UI_TARS or keep != 1:
                raise ValueError("MG_RESIDENT=1 requires UI-TARS, MG_GPUS=4, --keep-merged 1")
            from .learners import Learners
            resident = ResidentPolicy(stack, root, port)
            learners = Learners()
            stack.callback(learners.close)
        return _drive(root, ready, port, keep, limit, stop_after, poll, backbone, shared_anchor,
                      nokl, sampler_port, resident, learners)


def _drive(root, ready, port, keep, limit, stop_after, poll, backbone, shared_anchor,
           nokl, sampler_port, resident, learners):
    db = root / "queue.sqlite3"
    count = 0
    while True:
        state = bridge.current(db)
        started = time.monotonic()
        sampling_seconds = 0.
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
            serving = resident.select(version) if resident else policy(root, port, version, backbone=backbone)
            with serving as proc:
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
                    collecting = time.monotonic()
                    with local as sampler, judge_pipeline(root, uid) as submit:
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
                                if previous:
                                    submit()
                                log(f'{uid} {state.get("perturbation_type", "mixed")} ({version}) '
                                    f'{previous}/{len(state["task_ids"])} groups received')
                            time.sleep(poll)
                            state = bridge.current(db)
                            if state["batch_id"] != uid or state["policy_version"] != version:
                                raise RuntimeError("Another process changed the active assignment")
                        sampling_seconds = time.monotonic() - collecting
                        if sampler:
                            sampler.wait(timeout=120)
                finally:
                    ready.clear()
        if state["status"] != "ready":
            raise RuntimeError(f'Unexpected queue state {state["status"]}')
        uid = state["batch_id"]
        final = state["batch_index"] == state["total_batches"]
        extra = {}
        if learners is not None:
            stopping = (limit and count + 1 >= limit) or (stop_after and state["batch_index"] >= stop_after)
            extra.update(learners=learners, export=bool(final or stopping))
        update_start = time.monotonic()
        update(root, uid, cache_merged=bool(keep and not final), backbone=backbone, **extra,
               shared_anchor=shared_anchor, nokl=nokl)
        version = "policy-" + uid
        if bridge.current(db).get("published_version") != version:
            raise RuntimeError(f"Trainer did not commit {version}")
        report = json.loads((root / "checkpoints" / version / "batch.json").read_text())
        if report["actor"]["optimizer_steps"] != 1 or report["spec"]["parent_version"] != state["policy_version"]:
            raise RuntimeError(f"Unexpected update report for {version}")
        count += 1
        timing = dict(sampling_seconds=sampling_seconds, update_seconds=time.monotonic()-update_start,
                      elapsed_seconds=time.monotonic()-started)
        if (root / "logs").is_dir():
            (root / "logs" / f"timing-{uid}.json").write_text(json.dumps(timing))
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
        mode = os.environ.get("MG_REWARD_MODE", "legacy")
        plan = bridge.initialize(db, json.loads((PROJECT / "tasks_sub.json").read_text()), group_size=8,
                                 backbone=backbone, schedule="split", batch_size=8, reward_mode=mode)
        log(f'{backbone.name}: {plan["batches"]} {plan["schedule"]} batches scheduled in {db}')
        with bridge.transaction(db) as con:
            fingerprint = con.execute("SELECT fingerprint FROM config").fetchone()[0]
        log(f"Fixed MobileGym input fingerprint {fingerprint}")
        kl = "disabled (--nokl)" if args.nokl else f"{NORMAL_KL_COEF} vs frozen base"
        log(f"PPO weights {GROUP_WEIGHTS}, ordinary-token KL {kl}")
        if mode == "verified":
            log("Verified state rewards: Thought is diagnostic only; local bonus capped at 0.35")
        elif args.shared_anchor:
            log(f"Shared anchor: 0.7 R_thought + 0.3 R_action, omega={DEFAULT_OMEGA}, "
                f"beta={DEFAULT_RECOVERY_WEIGHT}, episode weight={DEFAULT_LOCAL_EPISODE_WEIGHT}")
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
