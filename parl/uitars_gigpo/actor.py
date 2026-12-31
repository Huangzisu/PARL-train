"""veRL PPO with lazy screenshot replay and one LoRA gradient sum per batch."""

from datetime import timedelta
import functools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.workers.actor.dp_actor import DataParallelPPOActor

from .models import processor_kwargs
from .objective import GROUP_WEIGHTS, NORMAL_KL_COEF


def replay_batches(steps, size, token_budget):
    """Keep rank order. Pair only short decisions; never pad or truncate."""
    if size not in (1, 2) or token_budget <= 0:
        raise ValueError("Use MG_REPLAY_STREAMS=1 or 2 and a positive MG_REPLAY_PAIR_TOKENS")
    batch, tokens = [], 0
    for step in steps:
        length = len(step["prompt_ids"]) + len(step["response_ids"])
        if batch and (len(batch) >= size or tokens + length > token_budget):
            yield batch
            batch, tokens = [], 0
        batch.append(step)
        tokens += length
    if batch:
        yield batch


def split_replay(steps, world_size):
    """Balance long contexts first, then preserve original replay order on each device."""
    loads = [0] * world_size
    owner = [0] * len(steps)
    lengths = [len(s["prompt_ids"]) + len(s["response_ids"]) for s in steps]
    for i in sorted(range(len(steps)), key=lengths.__getitem__, reverse=True):
        rank = min(range(world_size), key=loads.__getitem__)
        owner[i] = rank
        loads[rank] += lengths[i]
    shards = [[] for _ in loads]
    for rank, step in zip(owner, steps, strict=True):
        shards[rank].append(step)
    return shards


@torch.no_grad()
def _sync_lora(model, *, gradients):
    """Broadcast initial adapter weights, or sum accumulated gradients BEFORE clipping."""
    tensors = [p.grad if gradients else p for p in model.parameters() if p.requires_grad]
    if any(t is None for t in tensors):
        raise RuntimeError("An adapter parameter has no gradient on this rank")
    flat = torch.cat([t.reshape(-1) for t in tensors])
    if gradients:
        # Each shard already uses the full batch's denominator. Do not average twice.
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    else:
        dist.broadcast(flat, src=0)
    for dst, src in zip(tensors, flat.split([t.numel() for t in tensors]), strict=True):
        dst.copy_(src.view_as(dst))


def _full_policy_kl(log_policy, log_base, mask):
    """Sum KL(policy || frozen base) over valid response positions, in FP32."""
    per_token = (log_policy.exp() * (log_policy - log_base)).sum(dim=-1)
    return per_token.masked_fill(~mask, 0.).sum()


class ScreenshotActor(DataParallelPPOActor):
    """Use the selected backbone's native mRoPE calculation per unpadded step."""

    def __init__(self, config, model, optimizer, processor):
        super().__init__(config, model, optimizer)
        self.processor = processor
        self.logp_abs_sum = 0.0
        self.logp_max = 0.0
        self.started = time.monotonic()
        self.replayed = 0
        self.rank = dist.get_rank()
        self.device = next(model.parameters()).device
        self.pg_by_group = dict.fromkeys(GROUP_WEIGHTS, 0.)
        self.kl_loss = 0.
        self.kl_tokens = 0

    def _optimizer_step(self):
        # No per-microbatch collectives. Ranks may have unequal numbers of steps.
        if dist.get_world_size() > 1:
            _sync_lora(self.actor_module, gradients=True)
        return super()._optimizer_step()

    @functools.lru_cache(maxsize=2)
    def _vision(self, paths):
        if not paths:
            return {}
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        return dict(self.processor.image_processor(images=images, return_tensors="pt"))

    def _step_loss(self, step, normalization_tokens):
        """One unpadded screenshot. Only its response logits are ever materialized."""
        model = self.actor_module
        response = step["response_ids"]
        n = len(response)
        ids = torch.tensor([step["prompt_ids"] + response], dtype=torch.long, device=self.device)
        active = torch.tensor([step["loss_mask"]], dtype=torch.bool, device=self.device)
        paths = tuple(step["images"])
        vision = {k: v.to(ids.device) for k, v in self._vision(paths).items()}
        token_id = self.actor_module.config.image_token_id
        is_image, lengths = torch.unique_consecutive(ids[0, :-n].eq(token_id), return_counts=True)
        run_lengths = lengths[is_image].tolist()
        grid = vision.get("image_grid_thw")
        merge = self.processor.image_processor.merge_size ** 2
        expected = (grid.prod(-1) // merge).tolist() if grid is not None else []
        if run_lengths != expected:
            raise ValueError(f"Expanded image-token runs {run_lengths} do not match screenshot grids {expected}")
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                      use_cache=False, logits_to_keep=n + 1, **vision)
        group = step.get("loss_group", "normal")
        kl_denominator = step.get("kl_denominator", 0)
        if kl_denominator:
            if group != "normal":
                raise ValueError("Only ordinary steps may use base KL")
            # Finish the reference pass and restore LoRA BEFORE the differentiable
            # forward. Checkpoint recomputation during backward must also use LoRA.
            model.eval()
            try:
                with torch.no_grad(), model.disable_adapter():
                    log_base = F.log_softmax(model(**inputs).logits[:, :-1], dim=-1, dtype=torch.float32)
            finally:
                model.train()

        log_policy = F.log_softmax(model(**inputs).logits[:, :-1], dim=-1, dtype=torch.float32)
        selected = log_policy.gather(-1, ids[:, -n:, None]).squeeze(-1)
        old = torch.tensor([step["old_log_probs"]], dtype=torch.float32, device=self.device)
        advantages = torch.tensor([step["advantages"]], dtype=torch.float32, device=self.device)
        delta = (selected.detach() - old).abs()[active]
        self.logp_abs_sum += delta.sum().item()
        self.logp_max = max(self.logp_max, delta.max().item())

        # veRL returns a token mean for this row. Undo only its local mean and
        # use the full-batch denominator computed before sharding and filtering.
        pg, _ = compute_policy_loss_vanilla(
            old_log_prob=old, log_prob=selected, advantages=advantages, response_mask=active,
            loss_agg_mode="token-mean", config=self.config)
        count = sum(step["loss_mask"])
        pg = pg * (count / step.get("loss_denominator", normalization_tokens))
        self.pg_by_group[group] += pg.detach().item()
        if not kl_denominator:
            return pg
        kl = _full_policy_kl(log_policy, log_base, active) / kl_denominator
        self.kl_tokens += count
        self.kl_loss += kl.detach().item()
        return pg + NORMAL_KL_COEF * kl

    def update_screenshots(self, steps, normalization_tokens):
        """Accumulate one global update with different PPO and KL masks."""
        self.actor_module.train()
        self.actor_optimizer.zero_grad()
        size = int(os.getenv("MG_REPLAY_STREAMS", "1"))
        budget = int(os.getenv("MG_REPLAY_PAIR_TOKENS", "5600"))
        self.replay_waves = 0
        # Only overlap independent work: backward(i) with forward(i+1).
        # Chain backwards explicitly: the two streams share the same .grad buffers.
        side = torch.cuda.Stream(device=self.device) if size == 2 else None
        for batch in replay_batches(steps, size, budget):
            if len(batch) == 1:
                self._step_loss(batch[0], normalization_tokens).backward()
            else:
                main = torch.cuda.current_stream(self.device)
                side.wait_stream(main)
                self._step_loss(batch[0], normalization_tokens).backward()
                with torch.cuda.stream(side):
                    second = self._step_loss(batch[1], normalization_tokens)
                    side.wait_stream(main)
                    second.backward()
                    del second
                main.wait_stream(side)
            self.replay_waves += 1
            self.replayed += len(batch)
            if self.replayed % 50 < len(batch):
                seconds = time.monotonic() - self.started
                avg = seconds / self.replayed
                print(f"rank {self.rank} replayed {self.replayed}/{len(steps)} steps, "
                      f"{avg:.2f}s/step, ETA {(len(steps)-self.replayed)*avg/60:.1f} min",
                      file=sys.stderr, flush=True)
        grad_norm = self._optimizer_step()
        self.actor_optimizer.zero_grad()
        return float(grad_norm)


def train_one_batch(steps, *, model_path, output_dir, normalization_tokens, learning_rate=1e-5,
                    resume_dir=None, world_size=1, use_kl_loss=True, learners=None, export=True):
    """Called once by the trainer after scoring. Only the coordinator can publish a policy."""
    if world_size not in (1, 2, 4) or torch.cuda.device_count() != world_size:
        raise RuntimeError(f"Expose exactly {world_size} learner GPU(s) via CUDA_VISIBLE_DEVICES")
    if normalization_tokens <= 0 or normalization_tokens < sum(sum(s["loss_mask"]) for s in steps):
        raise ValueError("Invalid full-batch token count")
    expected_kl = sum(sum(s["loss_mask"]) for s in steps if s["loss_group"] == "normal") if use_kl_loss else 0
    if any(s["kl_denominator"] != (expected_kl if s["loss_group"] == "normal" else 0) for s in steps):
        raise ValueError("Replay KL denominators disagree with the selected training objective")
    # No padding or duplicated decisions when only one (or zero) steps survive filtering.
    world_size = min(world_size, max(1, len(steps)))
    shards = split_replay(steps, world_size)
    counts = [len(shard) for shard in shards]
    tokens = [sum(sum(s["loss_mask"]) for s in shard) for shard in shards]
    lengths = [sum(len(s["prompt_ids"]) + len(s["response_ids"]) for s in shard) for shard in shards]
    print(f"LoRA world_size={world_size}, steps={counts}, context_tokens={lengths}, "
          f"loss_tokens={tokens}, normalization_tokens={normalization_tokens}", file=sys.stderr, flush=True)
    output_dir = Path(output_dir)
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        work = Path(tmp).resolve()
        args = (shards, model_path, output_dir, normalization_tokens, learning_rate, resume_dir, work)
        if learners is not None:
            learners.run(args, export)
        elif world_size == 1:
            _train_rank(0, *args)
        else:
            torch.multiprocessing.spawn(_train_rank, args=args, nprocs=world_size, join=True)
        reports = [json.loads((work / f"rank-{i}.json").read_text()) for i in range(world_size)]
    first = reports[0]
    if any(r["optimizer_steps"] != 1 or r["replayed_steps"] != n or
           not math.isclose(r["grad_norm_before_clip"], first["grad_norm_before_clip"], rel_tol=1e-5)
           for r, n in zip(reports, counts, strict=True)):
        raise RuntimeError("Ranks disagree on replay counts or the synchronized gradient")
    kl_tokens = sum(r["kl_tokens"] for r in reports)
    if kl_tokens != expected_kl:
        raise RuntimeError(f"Expected {expected_kl} KL tokens, got {kl_tokens}")
    kl_loss = sum(r["kl_loss"] for r in reports)
    pg_loss = sum(r["policy_loss"] for r in reports)
    peak = [r["peak_gpu_gib"] for r in reports]
    seconds = [r["replay_seconds"] for r in reports]
    return dict(**{k: first[k] for k in ("projection_sha256",) if k in first},
                replay_waves_by_rank=[r.get("replay_waves", 0) for r in reports],
                world_size=world_size, steps_by_rank=counts, context_tokens_by_rank=lengths,
                replay_tokens_by_rank=tokens, replay_seconds_by_rank=seconds,
                replay_seconds=max(seconds), peak_gpu_gib_by_rank=peak, peak_gpu_gib=max(peak),
                optimizer_steps=1, trainable_parameters=first["trainable_parameters"],
                grad_norm_before_clip=first["grad_norm_before_clip"],
                policy_loss=pg_loss, policy_loss_by_group={
                    k: sum(r["policy_loss_by_group"][k] for r in reports) for k in GROUP_WEIGHTS},
                kl_tokens=kl_tokens, kl_loss=kl_loss, kl_penalty=NORMAL_KL_COEF * kl_loss,
                total_loss=pg_loss + NORMAL_KL_COEF * kl_loss,
                mean_abs_logprob_delta=sum(r["logp_abs_sum"] for r in reports) / sum(tokens) if steps else None,
                max_abs_logprob_delta=max(r["logp_max"] for r in reports) if steps else None)


def _load_policy(model_path, device, resume_dir):
    base = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
                                             **processor_kwargs(base.config.model_type))
    if resume_dir is None:
        model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.,
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
            task_type="CAUSAL_LM"))
    else:
        model = PeftModel.from_pretrained(base, Path(resume_dir) / "adapter", is_trainable=True)
    if os.environ.get("MG_GRAD_CHECKPOINTING", "1") != "0":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, processor


def _train_rank(rank, shards, model_path, output_dir, normalization_tokens, learning_rate, resume_dir, work,
                *, cache=None, export=True):
    world_size = len(shards)
    steps = shards[rank]
    torch.cuda.set_device(rank)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(rank)
    reuse = cache and cache["parent"] == resume_dir and cache["base"] == model_path
    if reuse:
        model, processor, optimizer = cache["state"]
    else:
        if cache is not None:
            cache.clear()
        model, processor = _load_policy(model_path, f"cuda:{rank}", resume_dir)
    vocab_size = model.get_input_embeddings().num_embeddings
    for step in steps:
        if max(max(step["prompt_ids"]), max(step["response_ids"])) >= vocab_size:
            raise ValueError(f"Token ID outside the model vocabulary for rollout {step['rollout_id']!r}")
    params = [p for p in model.parameters() if p.requires_grad]
    if not reuse:
        optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.)
    if not reuse and resume_dir is not None:
        optimizer.load_state_dict(torch.load(Path(resume_dir) / "optimizer.pt", map_location="cpu", weights_only=True))
    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate
    prior_steps = int(optimizer.state.get(params[0], {}).get("step", 0))
    if steps:
        result = _update_policy(steps, normalization_tokens, processor, model, optimizer,
                                rank=rank, world_size=world_size, rendezvous=work / "rdzv")
    else:
        # Preserve the original one AdamW step even on a completely zero batch.
        # Existing momentum must decay as it would after backpropagating zero losses.
        print("All advantages zero. Applying one zero-gradient AdamW step.", file=sys.stderr, flush=True)
        for param in params:
            param.grad = torch.zeros_like(param)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        result = dict(grad_norm_before_clip=0., policy_loss=0., logp_abs_sum=0., logp_max=0.,
                      policy_loss_by_group=dict.fromkeys(GROUP_WEIGHTS, 0.), kl_loss=0., kl_tokens=0,
                      replayed_steps=0, replay_seconds=0.)
    grad_norm = result["grad_norm_before_clip"]
    optimizer_steps = int(optimizer.state.get(params[0], {}).get("step", 0)) - prior_steps
    if optimizer_steps != 1 or not math.isfinite(grad_norm):
        raise RuntimeError(f"Uncommitted training result: steps={optimizer_steps}, norm={grad_norm}")
    if rank == 0:
        model.save_pretrained(output_dir / "adapter")
        torch.save(optimizer.state_dict(), output_dir / "optimizer.pt")
        if export:
            merged = model.merge_and_unload(safe_merge=True)
            merged.save_pretrained(output_dir / "merged", safe_serialization=True, max_shard_size="4GB")
            processor.save_pretrained(output_dir / "merged")
        else:
            result["projection_sha256"] = _projection_digest(model)
    if cache is not None:
        cache.clear()
        if not export:
            cache.update(parent=cache_parent(output_dir), base=model_path, state=(model, processor, optimizer))
        torch.cuda.empty_cache()
    result.update(optimizer_steps=optimizer_steps, trainable_parameters=sum(p.numel() for p in params),
                  peak_gpu_gib=torch.cuda.max_memory_allocated(rank) / 2**30)
    (work / f"rank-{rank}.json").write_text(json.dumps(result, allow_nan=False))


def cache_parent(stage):
    # train.run creates .policy-bNNNNN-<random> and atomically renames it.
    version = stage.name[1:].rsplit("-", 1)[0]
    if not version.startswith("policy-b") or not version[8:].isdigit():
        raise ValueError(f"Invalid policy stage: {stage}")
    return stage.parent / version


@torch.no_grad()
def _projection_digest(model):
    from .resident import projection_digest

    def projections():
        for i, layer in enumerate(model.get_base_model().model.language_model.layers):
            for proj in ("q_proj", "v_proj"):
                module = getattr(layer.self_attn, proj)
                # PEFT safe_merge replaces .data, so retain the original storage.
                weight = module.get_base_layer().weight.data
                try:
                    module.merge(safe_merge=True)
                    yield f"layers.{i}.self_attn.{proj}", module.get_base_layer().weight
                finally:
                    module.get_base_layer().weight.data = weight
                    module.merged_adapters.clear()
    return projection_digest(projections())


def _update_policy(steps, normalization_tokens, processor, model, optimizer, *, rank=0, world_size=1,
                   rendezvous):
    config = OmegaConf.create(dict(
        entropy_from_logits_with_chunking=False, use_torch_compile=False,
        ulysses_sequence_parallel_size=1, fsdp_config={"dtype": "bfloat16"},
        clip_ratio=.2, clip_ratio_low=.2, clip_ratio_high=.2, clip_ratio_c=3., grad_clip=1.))
    device = next(model.parameters()).device
    backend = "nccl" if world_size > 1 and device.type == "cuda" else "gloo"
    dist.init_process_group(backend, init_method=rendezvous.as_uri(), rank=rank,
                            world_size=world_size, timeout=timedelta(minutes=30))
    try:
        if world_size > 1:
            _sync_lora(model, gradients=False)
        worker = ScreenshotActor(config, model, optimizer, processor)
        grad_norm = worker.update_screenshots(steps, normalization_tokens)
        seconds = time.monotonic() - worker.started
        print(f"rank {rank} replayed {worker.replayed}/{len(steps)} steps in {seconds:.2f}s",
              file=sys.stderr, flush=True)
        return dict(grad_norm_before_clip=grad_norm, policy_loss=sum(worker.pg_by_group.values()),
                    replay_waves=worker.replay_waves,
                    policy_loss_by_group=worker.pg_by_group, kl_loss=worker.kl_loss,
                    kl_tokens=worker.kl_tokens, logp_abs_sum=worker.logp_abs_sum,
                    logp_max=worker.logp_max, replayed_steps=worker.replayed, replay_seconds=seconds)
    finally:
        ScreenshotActor._vision.cache_clear()
        dist.destroy_process_group()
