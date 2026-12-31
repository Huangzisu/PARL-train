"""UI-TARS only: publish the same BF16 projections as PEFT's safe_merge.

The HTTP front end is local, single-process. vLLM 0.11 broadcasts a collective
to all DP engines but returns only the first result, so require a fresh receipt
from every replica before exposing a new name.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import tempfile

from .models import UI_TARS, check_parent


def projection_digest(weights):
    import torch
    digest = hashlib.sha256()
    for key, tensor in weights:
        if tensor.dtype != torch.bfloat16 or not tensor.isfinite().all():
            raise ValueError(f"Invalid BF16 projection {key}")
        digest.update(key.encode())
        digest.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def merged_digest(directory):
    """Reference for checkpoints produced before resident mode."""
    from safetensors import safe_open
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    def projections():
        for i in range(28):
            for proj in ("q_proj", "v_proj"):
                name = f"layers.{i}.self_attn.{proj}"
                key = f"model.{name}.weight"
                with safe_open(directory / index[key], framework="pt") as shard:
                    yield name, shard.get_tensor(key)
    return projection_digest(projections())


def export_checkpoint(checkpoint):
    """Materialize a disposable serving copy after switching back to cold mode."""
    from .actor import _load_policy
    check_parent(checkpoint, UI_TARS.path)
    report = json.loads((checkpoint / "batch.json").read_text())
    expected = report["actor"]["projection_sha256"]
    model, processor = _load_policy(UI_TARS.path, "cuda:0", checkpoint)
    merged = model.merge_and_unload(safe_merge=True)
    with tempfile.TemporaryDirectory(dir=checkpoint) as tmp:
        stage = Path(tmp) / "merged"
        merged.save_pretrained(stage, safe_serialization=True, max_shard_size="4GB")
        processor.save_pretrained(stage)
        if merged_digest(stage) != expected:
            raise RuntimeError("Rebuilt checkpoint differs from the published policy")
        stage.rename(checkpoint / "merged")


class PolicyWorker:
    def parl_install(self, version, nonce):
        import torch
        from safetensors.torch import load_file
        directory = Path(os.environ["CHECKPOINT_ROOT"]) / version / "adapter"
        config = json.loads((directory / "adapter_config.json").read_text())
        if (config["peft_type"] != "LORA" or config["r"] != 16 or config["lora_alpha"] != 32
                or config["bias"] != "none" or any(config.get(k) for k in
                ("use_dora", "use_rslora", "fan_in_fan_out", "rank_pattern", "alpha_pattern", "modules_to_save"))):
            raise ValueError("Unsupported adapter; use the original serving path")
        state = load_file(directory / "adapter_model.safetensors", device=str(self.device))
        layers = self.model_runner.get_model().language_model.model.layers
        if len(layers) != 28 or self.parallel_config.tensor_parallel_size != 1:
            raise ValueError("Expected unsharded UI-TARS 1.5 7B")
        if not hasattr(self, "_parl_base"):
            self._parl_base = {}
        installed = []
        with torch.no_grad():
            for i, layer in enumerate(layers):
                attn = layer.self_attn
                q, _, v = attn.qkv_proj.weight.split([attn.q_size, attn.kv_size, attn.kv_size])
                for proj, target in (("q_proj", q), ("v_proj", v)):
                    name = f"layers.{i}.self_attn.{proj}"
                    prefix = f"base_model.model.model.language_model.{name}."
                    a, b = (state.pop(prefix + f"lora_{tag}.weight") for tag in "AB")
                    if a.dtype != torch.float32 or b.dtype != torch.float32:
                        raise ValueError("Expected FP32 LoRA")
                    if name not in self._parl_base:
                        self._parl_base[name] = target.clone()
                    # PEFT 0.17.1 safe_merge: round delta first, then add in BF16.
                    # Never subtract an earlier delta from a rounded weight.
                    target.copy_(self._parl_base[name] + ((b @ a) * 2.).to(target.dtype))
                    installed.append((name, target))
            if state:
                raise ValueError("Unexpected non-Q/V adapter parameters")
            digest = projection_digest(installed)
        rank = self.parallel_config.data_parallel_rank
        (Path(os.environ["PARL_RECEIPTS"]) / f"{nonce}-{rank}").write_text(digest)


async def policy_gate(request, call_next):
    from fastapi.responses import JSONResponse
    state = request.app.state
    if request.url.path != "/parl/install":
        if getattr(state, "parl_busy", False):
            return JSONResponse({"error": "policy unavailable"}, status_code=503)
        state.parl_requests = getattr(state, "parl_requests", 0) + 1
        try:
            return await call_next(request)
        finally:
            state.parl_requests -= 1

    if request.method != "POST" or not secrets.compare_digest(
            request.headers.get("x-parl-token", ""), os.environ["PARL_INSTALL_TOKEN"]):
        return JSONResponse({}, status_code=403)
    version = (await request.json())["version"]
    if not re.fullmatch(r"policy-b[0-9]{5}", version):
        return JSONResponse({}, status_code=400)
    if getattr(state, "parl_busy", False) or getattr(state, "parl_requests", 0):
        return JSONResponse({}, status_code=409)
    # Fail closed: an interrupted/partial install requires restarting the server.
    state.parl_busy = True
    directory = Path(os.environ["CHECKPOINT_ROOT"]) / version
    check_parent(directory, UI_TARS.path)
    report = json.loads((directory / "batch.json").read_text())
    expected = report["actor"].get("projection_sha256") or merged_digest(directory / "merged")
    nonce = secrets.token_hex(16)
    engine = state.engine_client
    await engine.collective_rpc("parl_install", args=(version, nonce), timeout=120)
    for rank in range(4):
        receipt = Path(os.environ["PARL_RECEIPTS"]) / f"{nonce}-{rank}"
        if receipt.read_text() != expected:
            raise RuntimeError(f"Rank {rank} differs from PEFT for {version}")
        receipt.unlink()
    await engine.reset_prefix_cache()
    name = UI_TARS.served_name(version)
    state.openai_serving_models.base_model_paths[0].name = name
    state.parl_busy = False
    return JSONResponse({"model": name, "projection_sha256": expected})


if __name__ == "__main__":
    import sys
    export_checkpoint(Path(sys.argv[1]))
