"""Consume one immutable, fully collected batch and publish one policy version."""

import argparse
from collections import Counter
from concurrent.futures import as_completed, ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from threading import Event, Lock
import time

from .advantages import (DEFAULT_LOCAL_EPISODE_WEIGHT, DEFAULT_OMEGA, DEFAULT_RECOVERY_WEIGHT, RECOVERY_REWARD,
                         SCORED_ROLES, SHARED_THOUGHT_WEIGHT, compute_batch_advantages, judge_rollout,
                         judge_prompt_hash, prepare_batch, token_advantages, validate_group, validate_replay)
from .bridge import (get_batch, load_judgment, load_judgment_parts, load_replays, mark_trained,
                     store_judgment, store_judgment_part)
from .judge_retry import JudgeUnavailable, NETWORK_ATTEMPTS
from .models import BACKBONES, GUI_OWL, UI_TARS, check_parent
from .objective import GROUP_WEIGHTS, NORMAL_KL_COEF, add_kl_argument, set_loss_denominators
from .recording import BASE_MODEL, MAX_CONTEXT, MEDIA_ROOT


PROJECT = Path(__file__).resolve().parents[1]
JUDGE_WORKERS = 32


def version_dir(root, version):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", version):
        raise ValueError(f"Invalid policy or batch identifier {version!r}")
    return root / version


def resolve_media(rows, media_root, max_context, max_images):
    media_root = media_root.resolve()
    resolved = {}
    for row in rows:
        if len(row["prompt_ids"]) + len(row["response_ids"]) > max_context:
            raise ValueError("Step exceeds --max-context; send the actual truncated sampler input")
        if len(row["images"]) > max_images:
            raise ValueError("Step exceeds --max-images")
        paths = []
        for ref in row["images"]:
            if ref not in resolved:
                path = (media_root / ref).resolve(strict=True)
                if not path.is_relative_to(media_root) or not path.is_file():
                    raise ValueError(f"Screenshot must be a file inside --media-root: {ref!r}")
                if re.fullmatch(r"[0-9a-fA-F]{64}", path.stem):
                    with path.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != path.stem.lower():
                            raise ValueError(f"Screenshot content does not match its SHA-256 filename: {ref!r}")
                resolved[ref] = str(path)
            paths.append(resolved[ref])
        row["images"] = paths


@contextmanager
def train_lock(db):
    with Path(str(db) + ".train.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another trainer is consuming this database") from exc
        yield


def judge_groups(db, uid, groups, screens, profile):
    """Resume complete groups and individual verified verdicts before issuing new requests."""
    results = [load_judgment(db, uid, group, profile=profile) for group in groups]
    pending = {i: [None] * len(g["rollouts"]) for i, g in enumerate(groups) if results[i] is None}
    done = len(groups) - len(pending)
    started = time.monotonic()
    fingerprints = {}
    for i in pending:
        raw = json.dumps([profile, groups[i]], sort_keys=True, separators=(",", ":"), allow_nan=False)
        fingerprints[groups[i]["task_id"]] = hashlib.sha256(raw.encode()).hexdigest()
    parts = load_judgment_parts(db, uid, fingerprints) if pending else {}
    print(f"{uid} judge workers={JUDGE_WORKERS}, cached {done}/{len(groups)} groups, "
          f"{len(parts)} partial verdicts, network attempts={NETWORK_ATTEMPTS}",
          file=sys.stderr, flush=True)
    if not pending:
        return results
    # One worker owns each (task, rollout). Serialize only the short SQLite writes.
    writer = Lock()
    stop = Event()

    def checkpoint(task, rid, role, compute):
        key = (task, rid, role)
        if key in parts:
            return parts[key]
        result = compute()
        with writer:
            store_judgment_part(db, uid, task, rid, role, fingerprints[task], result)
        return result

    failures = []
    consecutive_failures = 0
    pool = ThreadPoolExecutor(max_workers=JUDGE_WORKERS, thread_name_prefix="judge")
    try:
        options = {"gui_owl": True} if profile and profile.get("output_format") == GUI_OWL.key else {}
        jobs = {}
        for i in pending:
            group = groups[i]
            for j, rollout in enumerate(group["rollouts"]):
                save = partial(checkpoint, group["task_id"], rollout["rollout_id"])
                future = pool.submit(judge_rollout, group, j, screens_by_id=screens,
                                     checkpoint=save, stop=stop, **options)
                jobs[future] = i, j
        for future in as_completed(jobs):
            i, j = jobs.pop(future)
            try:
                pending[i][j] = future.result()
            except JudgeUnavailable as exc:
                failures.append(str(exc))
                consecutive_failures += 1
                print(f"{uid} {exc}", file=sys.stderr, flush=True)
                # Avoid spending the entire batch's retries on a sustained outage.
                if consecutive_failures >= JUDGE_WORKERS:
                    break
                continue
            except Exception as exc:
                exc.add_note(f"{uid} task={groups[i]['task_id']} rollout={groups[i]['rollouts'][j]['rollout_id']}")
                raise
            consecutive_failures = 0
            if all(r is not None for r in pending[i]):
                group = {**groups[i], "rollouts": pending.pop(i)}
                with writer:
                    results[i] = store_judgment(db, uid, group, profile=profile)
                done += 1
                print(f"{uid} judged {done}/{len(groups)} task groups, elapsed={time.monotonic()-started:.1f}s",
                      file=sys.stderr, flush=True)
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
    if failures:
        raise JudgeUnavailable(f"{uid} {done}/{len(groups)} groups complete, {len(failures)} exhausted "
                               f"network retries. Saved partial verdicts. Resume the same run. First: {failures[0]}")
    return results


def judge_recorded(args, meta, groups):
    """Validate accepted groups and cache verdicts. Never normalize a partial batch."""
    replays = {}
    for group in groups:
        validate_group(group, meta["group_size"])
        decisions = load_replays(args.db, meta["batch_id"], group)
        for cid, step in decisions.items():
            validate_replay(step, cid)
        replays.update(decisions)
    resolve_media(replays.values(), args.media_root, args.max_context, args.max_images)

    position = getattr(args, "judge_images", None)
    screens = None
    if position:
        index = {"first": 0, "last": -1}[position]
        if any(not step["images"] for step in replays.values()):
            raise ValueError("Visual judging requires a current screenshot for each decision")
        screens = {cid: step["images"][index] for cid, step in replays.items()}
    profile = judge_profile(position, gui_owl=meta.get("model_key") == GUI_OWL.key)
    judged = judge_groups(args.db, meta["batch_id"], groups, screens, profile)
    return replays, judged


def prepare_recorded(args, meta, groups):
    """Join each judged text step to its own immutable vLLM decision before backprop."""
    replays, judged = judge_recorded(args, meta, groups)
    scored = compute_batch_advantages(
        judged, expected_tasks=len(meta["task_ids"]), group_size=meta["group_size"],
        omega=args.omega, epsilon=args.epsilon, alpha_rec=args.alpha_rec,
        recovery_weight=args.recovery_weight, local_episode_weight=args.local_episode_weight,
        shared_anchor=getattr(args, "shared_anchor", False),
    )
    if meta.get("reward_mode") == "verified":
        from .verified import apply_verified
        apply_verified(scored, version=meta.get("credit_version", "verified_v1"))
    rows = []
    successes = anchors = training_tokens = 0
    for group in scored["groups"]:
        for rollout in group["rollouts"]:
            successes += rollout["reward"]
            anchors += int(rollout["anchor"] is not None)
            aligned = zip(rollout["completion_ids"], rollout["step_advantages"], strict=True)
            for cid, decision in aligned:
                step = replays.pop(cid)
                advantages, mask = token_advantages(decision["A_total"], step["token_roles"])
                training_tokens += sum(mask)
                rows.append({**step, "task_id": group["task_id"], "rollout_id": rollout["rollout_id"],
                             "loss_group": decision["loss_group"],
                             "perturbation_type": group["perturbation_type"], "recovery_awarded": bool(decision["R_rec"]),
                             "step_index": decision["step"] - 1, "completion_id": cid,
                             "advantages": advantages, "loss_mask": mask})
    trajectories = len(groups) * meta["group_size"]
    stats = dict(tasks=len(groups), trajectories=trajectories, successful_trajectories=successes,
                 success_rate=successes / trajectories, decision_steps=len(rows), anchor_steps=anchors,
                 scored_anchor_steps=scored["scored_anchor_steps"], recovery_candidates=scored["recovery_candidates"],
                 recovery_steps=len(scored["recovery_segments"]), training_tokens=training_tokens,
                 anchor_moments=scored["anchor_moments"], recovery_segments=scored["recovery_segments"],
                 anchor_moments_by_type=scored["anchor_moments_by_type"],
                 scored_anchor_steps_by_type=scored["scored_anchor_steps_by_type"])
    if "verified" in scored:
        stats["verified"] = scored["verified"]
    if meta.get("schedule") == "split":
        rolls = [r for g in groups for r in g["rollouts"]]
        reasons = Counter(m["reason"] for r in rolls for m in r["missed_attempts"])
        stats.update(missed_attempts=sum(reasons.values()), missed_by_reason=dict(reasons),
                     resampled_rollouts=sum(r["attempt"] > 1 for r in rolls))
    return rows, stats


def judge_profile(position, *, gui_owl=False):
    profile = {"image_position": position, "model": os.getenv("JUDGE_MODEL", ""), "version": 3, "mobilegym_state_judge": 1,
               "temperature": "provider_default",
               "prompt_sha256": judge_prompt_hash(visual=bool(position), gui_owl=gui_owl)}
    if gui_owl:
        profile["output_format"] = GUI_OWL.key
    return profile


def _type_report(groups, rows, kept, counts):
    report = {kind: dict(tasks=0, trajectories=0, successful_trajectories=0, recovery_steps=0,
                         decision_steps=0, replay_steps=0, training_tokens=n, replay_tokens=0,
                         tokens_by_group=dict.fromkeys(GROUP_WEIGHTS, 0),
                         loss_denominators={}) for kind, n in counts.items()}
    for group in groups:
        item = report[group["perturbation_type"]]
        item["tasks"] += 1
        item["trajectories"] += len(group["rollouts"])
        for rollout in group["rollouts"]:
            if "completion_ids" in rollout:
                reward = rollout.get("reward", rollout.get("rewards"))
            else:
                reward = rollout["success"]
            item["successful_trajectories"] += int(reward)
    for row in rows:
        item = report[row["perturbation_type"]]
        item["decision_steps"] += 1
        item["recovery_steps"] += int(row["recovery_awarded"])
        item["tokens_by_group"][row["loss_group"]] += sum(row["loss_mask"])
        item["loss_denominators"][row["loss_group"]] = row["loss_denominator"]
    for row in kept:
        item = report[row["perturbation_type"]]
        item["replay_steps"] += 1
        item["replay_tokens"] += sum(row["loss_mask"])
    for item in report.values():
        item["success_rate"] = item["successful_trajectories"] / item["trajectories"]
    return report


def select_for_replay(rows):
    """Keep steps with nonzero PPO advantages or an active reference KL term."""
    keep = [row for row in rows if row.get("kl_denominator") or any(
        active and value != 0.0
        for active, value in zip(row["loss_mask"], row["advantages"], strict=True)
    )]
    return keep, dict(replay_steps=len(keep), skipped_zero_advantage_steps=len(rows) - len(keep),
                      replay_tokens=sum(sum(row["loss_mask"]) for row in keep))


def run(args, *, learners=None, export=True):
    params = (args.local_episode_weight, args.omega, args.epsilon, args.alpha_rec, args.recovery_weight, args.lr)
    if not all(map(math.isfinite, params)):
        raise ValueError("Training parameters must be finite")
    if args.lr <= 0 or args.epsilon <= 0 or args.max_context <= 0:
        raise ValueError("lr, epsilon and max-context must be positive")
    meta, groups = get_batch(args.db, args.batch_id)
    backbone = BACKBONES[meta.get("model_key", UI_TARS.key)]
    if args.base_model.resolve() != backbone.path.resolve():
        raise ValueError(f"Queue expects {backbone.path}, got --base-model {args.base_model}")
    groups = sorted(groups, key=lambda g: g["task_id"])
    if not groups or len(groups) != len(meta["task_ids"]) or {g["task_id"] for g in groups} != set(meta["task_ids"]):
        raise ValueError("Stored groups do not match the scheduled tasks")
    assigned = meta.get("perturbation_by_task")
    if assigned is None:
        assigned = dict.fromkeys(meta["task_ids"], meta["perturbation_type"])
    if any(g["policy_version"] != meta["policy_version"] or
           g["perturbation_type"] != assigned[g["task_id"]] for g in groups):
        raise ValueError("A group differs from the batch policy or perturbation type")
    parent = meta["policy_version"]
    version = "policy-" + meta["batch_id"]
    last = version_dir(args.output_root, parent) if parent != "base" else None
    if last is not None and not args.prepare_only:
        check_parent(last, args.base_model)
        if meta.get("schedule") == "split":
            parent_spec = json.loads((last / "batch.json").read_text())["spec"]
            if parent_spec.get("reward_mode", "legacy") != meta.get("reward_mode", "legacy"):
                raise ValueError("Parent checkpoint belongs to a different reward mode")
    dest = version_dir(args.output_root, version)
    digest = hashlib.sha256()
    for group in groups:
        digest.update(json.dumps(group, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    spec = dict(batch_id=meta["batch_id"], parent_version=parent, policy_version=version,
                input_sha256=digest.hexdigest(), base_model=str(args.base_model.resolve()),
                local_episode_weight=args.local_episode_weight, omega=args.omega,
                epsilon=args.epsilon, alpha_rec=args.alpha_rec,
                recovery_weight=args.recovery_weight, recovery_roles=list(SCORED_ROLES), learning_rate=args.lr)
    use_kl_loss = not getattr(args, "nokl", False)
    spec.update(episode_weight_scope="all_steps", loss_aggregation="mean_of_type_group_token_means",
                loss_group_weights=GROUP_WEIGHTS.copy(), empty_group_policy="renormalize_present",
                use_kl_loss=use_kl_loss, kl_loss_coef=NORMAL_KL_COEF if use_kl_loss else 0.,
                kl_reference="frozen_base" if use_kl_loss else None,
                kl_scope="normal_tokens" if use_kl_loss else None,
                kl_loss_type="full_vocab_policy_to_base" if use_kl_loss else None)
    shared_anchor = getattr(args, "shared_anchor", False)
    if shared_anchor:
        spec.update(advantage_mode="shared_anchor", anchor_thought_weight=SHARED_THOUGHT_WEIGHT,
                    anchor_normalization="weighted_reward_by_perturbation_type")
    if meta.get("schedule") in ("mixed", "split"):
        spec.update(schedule=meta["schedule"])
    if meta.get("schedule") == "split":
        spec.update(input_fingerprint=meta["input_fingerprint"], generation_seed_rule="per_step_v1",
                    generation_root_seed=42)
    if meta.get("reward_mode") == "verified":
        from .verified import ANCHOR_CAP, RECOVERY_CAP, PARTIAL_CAP
        if (not shared_anchor or args.local_episode_weight != 1 or args.omega != DEFAULT_OMEGA
                or args.recovery_weight != DEFAULT_RECOVERY_WEIGHT or args.epsilon != 1e-6):
            raise ValueError("Verified mode requires the default shared-anchor diagnostic settings")
        credit_version = meta.get("credit_version", "verified_v1")
        if credit_version == "verified_v2":
            spec["credit_v2_from"] = meta["credit_v2_from"]
        if last is not None and not args.prepare_only:
            parent_mode = parent_spec["advantage_mode"]
            expected = "verified_v1" if int(meta["batch_id"][1:]) == meta.get("credit_v2_from") else credit_version
            if parent_mode != expected or (parent_mode == "verified_v2" and
                                           parent_spec["credit_v2_from"] != spec["credit_v2_from"]):
                raise ValueError("Unexpected change of verified credit rule")
        spec.update(reward_mode="verified", advantage_mode=credit_version, anchor_thought_weight=0.,
                    anchor_normalization="bounded_state", anchor_cap=ANCHOR_CAP, recovery_cap=RECOVERY_CAP,
                    partial_cap=PARTIAL_CAP, plan_date="2026-12-29", omega=None, recovery_weight=None,
                    alpha_rec=None, legacy_diagnostic_thought_weight=SHARED_THOUGHT_WEIGHT)
    position = getattr(args, "judge_images", None)
    if "completion_ids" in groups[0]["rollouts"][0]:
        spec["visual_judge" if position else "text_judge"] = judge_profile(position, gui_owl=backbone == GUI_OWL)
    elif position:
        raise ValueError("--judge-images requires recorded completion_ids")
    if dest.exists() and not args.prepare_only:
        saved = json.loads((dest / "batch.json").read_text())
        # Before each weight was introduced its corresponding term was added in full.
        if {"local_episode_weight": 1.0, "recovery_weight": 1.0, **saved["spec"]} != spec:
            raise ValueError(f"Checkpoint {dest} already exists with different inputs or parameters")
        mark_trained(args.db, args.batch_id, version)
        return saved
    if meta["status"] == "trained" and not args.prepare_only:
        raise ValueError(f"This batch was already trained. Locate its published checkpoint under --output-root: {dest}")

    if "completion_ids" in groups[0]["rollouts"][0]:
        rows, stats = prepare_recorded(args, meta, groups)
    else:
        rows, stats = prepare_batch(groups, group_size=meta["group_size"],
                                    expected_tasks=len(meta["task_ids"]), omega=args.omega,
                                    epsilon=args.epsilon, alpha_rec=args.alpha_rec,
                                    recovery_weight=args.recovery_weight,
                                    local_episode_weight=args.local_episode_weight, shared_anchor=shared_anchor)
        resolve_media(rows, args.media_root, args.max_context, args.max_images)
    counts = set_loss_denominators(rows, use_kl_loss=use_kl_loss)
    kept, replay = select_for_replay(rows)
    if sum(counts.values()) != stats["training_tokens"] or (counts and set(counts) != set(assigned.values())):
        raise ValueError("Missing perturbation or mismatched loss token counts")
    if counts:
        stats["by_perturbation"] = _type_report(groups, rows, kept, counts)
        stats["tokens_by_group"] = {
            group: sum(t["tokens_by_group"][group] for t in stats["by_perturbation"].values())
            for group in GROUP_WEIGHTS
        }
        kl = f"{NORMAL_KL_COEF} vs frozen base" if use_kl_loss else "disabled (--nokl)"
        print(f'{args.batch_id} tokens={stats["tokens_by_group"]} weights={GROUP_WEIGHTS} '
              f'normal KL={kl}', file=sys.stderr, flush=True)
    rows = kept
    stats.update(replay)
    print(f"{args.batch_id} replay {len(rows)}/{stats['decision_steps']} steps, "
          f"skipped_zero_advantage_steps={stats['skipped_zero_advantage_steps']}, "
          f"replay_tokens={stats['replay_tokens']}, normalization_tokens={stats['training_tokens']}",
          file=sys.stderr, flush=True)
    report = {"spec": spec, "advantages": stats}
    if args.prepare_only:
        return report

    from .actor import train_one_batch
    args.output_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=args.output_root))
    try:
        started = time.monotonic()
        extra = {} if learners is None else {"learners": learners, "export": export}
        report["actor"] = train_one_batch(rows, model_path=args.base_model, **extra,
                                          output_dir=stage, learning_rate=args.lr, resume_dir=last,
                                          world_size=getattr(args, "world_size", 1),
                                          normalization_tokens=stats["training_tokens"], use_kl_loss=use_kl_loss)
        report["actor"]["elapsed_seconds"] = time.monotonic() - started
        if getattr(args, "cache_merged", False):
            # Only exports explicitly produced as disposable serving caches may be pruned.
            report["merged_cache"] = True
        (stage / "batch.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                    allow_nan=False) + "\n")
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    mark_trained(args.db, args.batch_id, version)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=PROJECT / "run/queue.sqlite3")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--media-root", type=Path, default=MEDIA_ROOT)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "run/checkpoints")
    parser.add_argument("--local-episode-weight", "--lambda", type=float, default=DEFAULT_LOCAL_EPISODE_WEIGHT,
                        help="Scale A_E on every step, including normal steps (default: 1.0)")
    parser.add_argument("--omega", type=float, default=DEFAULT_OMEGA)
    add_kl_argument(parser)
    parser.add_argument("--shared-anchor", action="store_true",
                        help="Normalize 0.7 * R_thought + 0.3 * R_action per perturbation type, then share across the anchor response")
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--alpha-rec", type=float, default=RECOVERY_REWARD, choices=[RECOVERY_REWARD])
    parser.add_argument("--recovery-weight", "--beta", type=float, default=DEFAULT_RECOVERY_WEIGHT)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--world-size", type=int, choices=(1, 2, 4), default=1,
                        help="Number of visible learner GPUs.")
    parser.add_argument("--max-context", type=int, default=MAX_CONTEXT)
    parser.add_argument("--cache-merged", action="store_true",
                        help="Allow the online runner to expire this batch's merged serving copy")
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--judge-images", choices=("first", "last"),
                        help="Send the first or last image of each selected step to the external judge")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error(f"Unknown database: {args.db}")
    return args


def main():
    args = parse_args()
    with train_lock(args.db):
        print(json.dumps(run(args), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
