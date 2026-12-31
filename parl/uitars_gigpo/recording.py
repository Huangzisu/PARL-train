"""Record the exact vLLM inputs and selected tokens on the learner host."""

import base64
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.request

from .advantages import validate_replay
from .models import GUI_OWL, UI_TARS
from .owl_output import OPEN, split_owl


BASE_MODEL = UI_TARS.path
MAX_CONTEXT = 16384
MEDIA_ROOT = Path(__file__).resolve().parents[1] / "run/media"
SAMPLING = {
    "temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
    "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    "n": 1, "stream": False, "skip_special_tokens": True,
}


def save_image(url, root):
    header, _, encoded = url.partition(",")
    match = re.fullmatch(r"data:image/(png|jpeg|jpg|webp);base64", header, re.IGNORECASE)
    if not match or not encoded:
        raise ValueError("Use inline data:image/png, jpeg or webp base64 screenshots")
    raw = base64.b64decode(encoded, validate=True)
    name = hashlib.sha256(raw).hexdigest() + "." + match[1].lower()
    target = root / name
    if not target.exists():
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
            temp.write(raw)
        os.replace(temp.name, target)
    return name


def collect_images(messages, root):
    images = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            continue
        for part in content:
            if part["type"] == "image_url":
                images.append(save_image(part["image_url"]["url"], root))
            elif part["type"] != "text":
                raise ValueError("Only text and image_url parts can be replayed")
    if not images:
        raise ValueError("Expected at least one UI screenshot")
    return images


@lru_cache(maxsize=2)
def _tokenizer(base_model=BASE_MODEL):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(base_model / "tokenizer.json"))


def response_roles(ids, text, base_model=BASE_MODEL):
    # Decode sampled IDs directly. Re-encoding message.content would lose box delimiters
    # and EOS, and may split sampled tokens differently.
    tokenizer = _tokenizer(base_model)
    if base_model == GUI_OWL.path and tokenizer.decode(ids).strip() != text.strip():
        raise ValueError("vLLM message differs from decoded response IDs. Check stop strings and tokenizer")
    pieces = [tokenizer.decode([token], skip_special_tokens=False) for token in ids]
    decoded = "".join(pieces)
    owl = split_owl(decoded) if base_model == GUI_OWL.path else None
    action_end = len(decoded)
    if owl is not None:
        # In native GUI-Owl output "Action:" introduces the intent, not the tool.
        boundary = decoded.index(OPEN) if owl[1] else len(decoded)
        action_end = boundary + len(owl[1])
    else:
        match = re.search(r"(?im)(?:^|\s)(Action\s*[:：])", decoded)
        if not match and not re.match(r"(?i)^\s*Thought\s*[:：]", decoded):
            raise ValueError("Expected Thought: or Action: output")
        boundary = match.start(1) if match else len(decoded)
    roles = []
    offset = 0
    for piece in pieces:
        end = offset + len(piece)
        if (piece in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
                or offset < boundary < end or end > action_end):
            roles.append("ignore")
        else:
            roles.append("thought" if offset < boundary else "action")
        offset = end
    return roles


def forward_chat(payload, policy_version, endpoint, media_root, *, backbone=UI_TARS):
    """One non-streaming decision per request, using the actor's unwarped distribution."""
    model = backbone.served_name(policy_version)
    # Keep the existing sampler's versioned name as a bridge alias only.
    if payload.get("model") not in (model, UI_TARS.served_name(policy_version)):
        raise ValueError(f"Expected active policy {model}")
    for key, expected in SAMPLING.items():
        if payload.get(key, expected) != expected:
            raise ValueError(f"Training replay requires {key}={expected}")
    supported = set(SAMPLING) | {
        "model", "messages", "max_tokens", "max_completion_tokens", "seed", "user",
        "logprobs", "top_logprobs", "return_token_ids", "stop",
    }
    extra = payload.keys() - supported
    if extra or payload.get("stop"):
        raise ValueError(f"Unsupported replay options: {sorted(extra) if extra else ['stop']}")
    images = collect_images(payload["messages"], media_root)
    request = {**payload, **SAMPLING, "model": model, "return_token_ids": True, "logprobs": True,
               "top_logprobs": 0}
    upstream = urllib.request.Request(endpoint, data=json.dumps(request).encode(),
                                      headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(upstream, timeout=300) as response:
        result = json.load(response)
    if result["model"] != model or not result["id"] or len(result["choices"]) != 1:
        raise ValueError("Unexpected vLLM policy or completion count")
    choice = result["choices"][0]
    ids = choice["token_ids"]
    if backbone == UI_TARS:
        # Share one text between the simulator, history and judge. vLLM's
        # incremental decoder can omit an incomplete final UTF-8 sequence.
        choice["message"]["content"] = _tokenizer(backbone.path).decode(
            ids, skip_special_tokens=SAMPLING["skip_special_tokens"])
    text = choice["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing policy response text")
    step = {
        "prompt_ids": result["prompt_token_ids"], "response_ids": ids, "images": images,
        "old_log_probs": [item["logprob"] for item in choice["logprobs"]["content"]],
        "token_roles": response_roles(ids, text, backbone.path),
    }
    if len(step["prompt_ids"]) + len(ids) > MAX_CONTEXT:
        raise ValueError(f"Recorded decision exceeds {MAX_CONTEXT} tokens including image tokens")
    validate_replay(step, result["id"])
    result["model"] = payload["model"]
    # Avoid shipping the entire expanded prompt and logprobs back across the tunnel.
    if not payload.get("return_token_ids"):
        del result["prompt_token_ids"], choice["token_ids"]
    if not payload.get("logprobs"):
        choice["logprobs"] = None
    return result, step
