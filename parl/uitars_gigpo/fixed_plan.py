"""Read the precommitted training inputs. No model, sampling RNG or reward enters the plan."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ("tasks_sub.json", "pert.json", "batch_plan.jsonl")


@dataclass(frozen=True)
class FixedPlan:
    fingerprint: str
    tasks: dict
    spec: dict
    batches: dict
    conditions: dict


def read_plan(root=ROOT):
    lock = (root / "experiment.sha256").read_bytes()
    expected = {name: digest for digest, name in
                (line.split() for line in lock.decode().splitlines())}
    if set(expected) != set(FILES):
        raise ValueError("Incomplete MobileGym input manifest")
    payload = {}
    for name in FILES:
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[name]:
            raise ValueError(f"Fixed MobileGym input changed: {name}. Restore the original file.")
        payload[name] = raw
    rows = json.loads(payload["tasks_sub.json"])
    tasks = {r["task_id"]: r for r in rows}
    spec = json.loads(payload["pert.json"])
    kinds = spec["perturbations_list"]
    if len(rows) != 160 or len(tasks) != 160 or len(kinds) != 12 or len(set(kinds)) != 12:
        raise ValueError("Expected 160 distinct train instances and 12 perturbations")
    for task, row in tasks.items():
        if not (isinstance(row["params"], dict) and row["task_desc"].strip()
                and type(row["task_seed"]) is int and row["max_steps"] >= 10):
            raise ValueError(f"Invalid task instance {task}")
    batches, conditions = {}, {}
    for i, line in enumerate(payload["batch_plan.jsonl"].splitlines()):
        batch = json.loads(line)
        uid, kind = batch["batch_id"], batch["kind"]
        if uid != f"b{i+1:05d}" or kind != kinds[i % 12] or len(batch["tasks"]) != 8:
            raise ValueError(f"Invalid batch order or size at {uid}")
        if i % 12 == 0:
            seen = set()
        ids = []
        for entry in batch["tasks"]:
            task = entry["task_id"]
            if task not in tasks or task in seen or (task, kind) in conditions:
                raise ValueError(f"Unknown or repeated task {task} in {uid}")
            variant, anchors = entry["variant_index"], entry["planned_anchors"]
            if (type(variant) is not int or not 0 <= variant < len(spec["types"][kind]["variants"])
                    or len(anchors) != 8 or any(type(a) is not int or not 2 <= a <= 10 for a in anchors)):
                raise ValueError(f"Invalid intervention in {uid} for {task}")
            seen.add(task)
            ids.append(task)
            conditions[task, kind] = (variant, tuple(anchors))
        batches[uid] = (kind, ids)
    if len(batches) != 240 or len(conditions) != 1920:
        raise ValueError("Incomplete task × perturbation coverage")
    plan = FixedPlan(hashlib.sha256(lock).hexdigest(), tasks, spec, batches, conditions)
    override = os.environ.get("MG_SHUFFLE_PLAN")
    if override:
        from .shuffle import shuffled
        config = json.loads(Path(override).read_text())
        plan, expected = shuffled(plan, config["frozen"], config["seed"])
        if config != expected:
            raise ValueError("Shuffle manifest differs from the reproducible schedule")
    return plan


if __name__ == "__main__":
    plan = read_plan()
    print(f"OK {len(plan.tasks)} tasks, {len(plan.batches)} batches, {len(plan.conditions)} conditions, "
          f"{8*len(plan.conditions)} rollouts, input fingerprint {plan.fingerprint}")
