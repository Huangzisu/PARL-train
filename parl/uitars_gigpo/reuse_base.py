"""Start an independent online run with the recorded Base batch and its cached judgments."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from . import bridge, online, train
from .advantages import validate_group, validate_replay
from .models import BACKBONES, GUI_OWL
from .objective import add_kl_argument


SOURCES = {"ui-tars": "mixed-160-12-t8r8", "gui-owl": "gui-owl-1.5-8b-instruct-new"}
FIRST = "b00001"
MARKER = "base_import.json"


def _copy_media(source, target, ref):
    # Recorded media are content-addressed. Give the new run independent files.
    if not re.fullmatch(r"[0-9a-f]{64}\.(?:png|jpe?g|webp)", ref):
        raise ValueError(f"Unexpected screenshot reference: {ref!r}")
    path = source / ref
    if path.is_symlink():
        raise ValueError(f"Unexpected screenshot link: {ref}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != path.stem:
        raise ValueError(f"Screenshot does not match its name: {ref}")
    (target / ref).write_bytes(data)


def _check_judge(profile, backbone):
    expected = train.judge_profile("last", gui_owl=backbone == GUI_OWL)
    if not expected["model"]:
        expected["model"] = profile.get("model")
    if not expected["model"] or profile != expected:
        raise ValueError("Base batch judge settings differ. Check JUDGE_MODEL, prompts and pert.json.")


def _populate(src, dst, source, stage, backbone, meta):
    cfg = src.execute("SELECT * FROM config").fetchone()
    if bridge._queue_model(cfg) != backbone:
        raise ValueError("Source run belongs to a different model")
    if cfg["fingerprint"] != dst.execute("SELECT fingerprint FROM config").fetchone()[0]:
        raise ValueError("Source and target task schedules differ")
    batch = src.execute("SELECT * FROM batches WHERE idx=1").fetchone()
    if (batch["batch_id"] != FIRST or batch["policy"] != "base"
            or json.loads(batch["tasks"]) != meta["perturbation_by_task"]):
        raise ValueError("Expected the matching Base batch b00001")
    descriptions = dict(dst.execute("SELECT task_id,description FROM task_descriptions"))
    profile = None
    screens = set()
    steps = 0
    for i, task in enumerate(meta["task_ids"], 1):
        pair = src.execute("""SELECT g.payload, j.payload FROM groups_data g
                              JOIN judgments j USING(batch_id,task)
                              WHERE g.batch_id=? AND g.task=?""", (FIRST, task)).fetchone()
        if not pair:
            raise ValueError(f"Missing rollout or cached judgment for {task}")
        group, judged = map(json.loads, pair)
        validate_group(group, meta["group_size"])
        if profile is None:
            profile = judged.get("judge_profile") or {}
            _check_judge(profile, backbone)
        expected = dict(task_id=task, task_desc=descriptions[task], policy_version="base",
                        perturbation_type=meta["perturbation_by_task"][task])
        if (judged.get("judge_profile") != profile or
                any(obj.get(k) != v for obj in (group, judged) for k, v in expected.items())):
            raise ValueError(f"Task, policy or judge mismatch for {task}")
        answers = {}
        for roll, score in zip(group["rollouts"], judged["rollouts"], strict=True):
            if any(score.get(k) != v for k, v in roll.items()) or not {"anchor_scores", "recovery"} <= score.keys():
                raise ValueError(f"Cached scores differ from rollout for {task}")
            for cid, answer in zip(roll["completion_ids"], roll["steps"], strict=True):
                if cid in answers:
                    raise ValueError(f"Duplicate completion in {task}")
                answers[cid] = answer
        # Only bound responses from this task. Never import retries or later policies.
        for row in src.execute("""SELECT completion_id,answer,replay FROM decisions
                                  WHERE batch_id=? AND policy='base' AND task=?""", (FIRST, task)):
            cid, answer, raw = row
            if answers.pop(cid, None) != answer:
                raise ValueError(f"Completion mismatch for {task}: {cid}")
            step = json.loads(raw)
            validate_replay(step, cid)
            if not step["images"]:
                raise ValueError(f"Missing screenshots for {cid}")
            for ref in step["images"]:
                if ref not in screens:
                    _copy_media(source / "media", stage / "media", ref)
                    screens.add(ref)
            dst.execute("""INSERT INTO decisions(completion_id,batch_id,policy,answer,replay,task)
                           VALUES(?,?,'base',?,?,?)""", (cid, FIRST, answer, raw, task))
            steps += 1
        if answers:
            raise ValueError(f"Missing {len(answers)} Base completions for {task}")
        dst.execute("INSERT INTO groups_data VALUES(?,?,?)", (FIRST, task, pair[0]))
        dst.execute("INSERT INTO judgments VALUES(?,?,?)", (FIRST, task, pair[1]))
        if i % 16 == 0:
            online.log(f"Imported {i}/{len(meta['task_ids'])} Base groups, {steps} decisions")
    return dict(source=str(source), model=backbone.key, judge_profile=profile,
                groups=len(meta["task_ids"]), steps=steps, screenshots=len(screens))


def prepare(source, root, backbone):
    """Publish only a complete, ready queue. Rerunning never rewinds an existing run."""
    source, root = source.resolve(), root.resolve()
    if root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Source and destination must be separate directories")
    if root.exists():
        marker = root / MARKER
        db = root / "queue.sqlite3"
        if not marker.is_file() or not db.is_file():
            raise ValueError(f"Refusing to overwrite existing directory {root}. Choose a new --run-dir.")
        info = json.loads(marker.read_text())
        if info["source"] != str(source) or info["model"] != backbone.key:
            raise ValueError("Destination was initialized from a different source")
        state = bridge.current(db)
        if state["status"] == "unopened" or state["model_key"] != backbone.key:
            raise ValueError("Invalid imported queue")
        if state["batch_id"] == FIRST and not state["published_version"]:
            _check_judge(info["judge_profile"], backbone)
            with bridge.transaction(db) as con:
                cached = con.execute("SELECT count(*) FROM judgments WHERE batch_id=?", (FIRST,)).fetchone()[0]
            if state["status"] != "ready" or cached != info["groups"]:
                raise ValueError("Incomplete imported batch. Refusing to resample or rejudge it.")
        online.log(f"Resuming {root} at {state['batch_id']} ({state['status']})")
        return info

    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".base-import-", dir=root.parent) as tmp:
        stage = Path(tmp) / "run"
        db = stage / "queue.sqlite3"
        bridge.initialize(db, json.loads((online.PROJECT / "tasks_sub.json").read_text()),
                          seed=42, group_size=8, backbone=backbone)
        meta = bridge.open_batch(db, "base")
        (stage / "media").mkdir()
        uri = (source / "queue.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as src, bridge.transaction(db, write=True) as dst:
            src.row_factory = sqlite3.Row
            src.execute("BEGIN")
            info = _populate(src, dst, source, stage, backbone, meta)
        if bridge.current(db)["status"] != "ready":
            raise RuntimeError("Incomplete Base batch")
        (stage / MARKER).write_text(json.dumps(info, indent=2) + "\n")
        stage.rename(root)
    online.log(f"{root} ready. Base rollouts and cached scores imported. No old weights copied.")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Additional options are forwarded to run_online.sh.")
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("--run-dir", type=Path, help="New experiment directory, default run/<model>-v2")
    parser.add_argument("--prepare-only", action="store_true", help="Import and validate without starting training")
    add_kl_argument(parser)
    opts, extra = parser.parse_known_args()
    run_dir = opts.run_dir or Path("run") / (opts.model + "-v2")
    argv = ["--model", opts.model, "--run-dir", str(run_dir), "--shared-anchor", "--keep-merged", "0", *extra]
    if opts.nokl:
        argv.append("--nokl")
    args = online.parse_args(argv)
    if args.model != opts.model or args.run_dir != run_dir:
        parser.error("Specify the model and destination only once")
    try:
        info = prepare(online.PROJECT / "run" / SOURCES[opts.model], run_dir, BACKBONES[opts.model])
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if not opts.prepare_only:
        if not os.getenv("JUDGE_MODEL"):
            os.environ["JUDGE_MODEL"] = info["judge_profile"]["model"]
        os.execvp("bash", ["bash", "scripts/run_online.sh", *argv])


if __name__ == "__main__":
    main()
