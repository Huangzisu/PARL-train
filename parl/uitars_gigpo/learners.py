"""One long-lived learner process per GPU, with synchronous batch boundaries."""
from contextlib import redirect_stderr, redirect_stdout
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import traceback


def _serve(rank, pipe):
    os.environ.update(OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
    if os.getenv("MG_REPLAY_STREAMS") == "2":
        # Variable sequence lengths otherwise fragment the per-stream pools.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for key in list(os.environ):
        if key.startswith("JUDGE_"):
            del os.environ[key]
    cache = {}
    try:
        while True:
            job = pipe.recv()
            if job is None:
                return
            logfile, args, export = job
            with logfile.open("a", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
                from .actor import _train_rank
                _train_rank(rank, *args, cache=cache, export=export)
            pipe.send(None)
    except EOFError:
        return
    except BaseException:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


class Learners:
    def __init__(self):
        self.workers = {}

    def run(self, args, export):
        shards, _, output_dir, *_ = args
        logfile = output_dir.parents[1] / "logs" / "resident-train.log"
        ctx = mp.get_context("spawn")
        for rank in range(len(shards)):
            if rank not in self.workers:
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_serve, args=(rank, child))
                process.start()
                child.close()
                self.workers[rank] = (process, parent)
            _, pipe = self.workers[rank]
            pipe.send((logfile, args, export))
        pending = {self.workers[i][1] for i in range(len(shards))}
        while pending:
            for pipe in wait(pending):
                error = pipe.recv()
                if error:
                    raise RuntimeError(f"Resident training failed:\n{error}")
                pending.remove(pipe)

    def close(self):
        for process, pipe in self.workers.values():
            if process.is_alive():
                try:
                    pipe.send(None)
                except OSError:
                    pass
            pipe.close()
        for process, _ in self.workers.values():
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        self.workers.clear()
