"""Check local model files without allocating a GPU or opening the training queue."""

import argparse
import json
import sys

from .models import BACKBONES, GUI_OWL, UI_TARS


SOURCES = {
    GUI_OWL.key: ("mPLUG/GUI-Owl-1.5-8B-Instruct", "06d5faecff74840bab2be2425e9c42667a5d04fc"),
    UI_TARS.key: ("ByteDance-Seed/UI-TARS-1.5-7B", "main"),
}


def check_model(model):
    root = model.path
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        if not (root / name).stat().st_size:
            raise ValueError(f"Empty file: {root / name}")
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != model.model_type:
        raise ValueError(f"Expected {model.model_type} in {root}")
    index = root / "model.safetensors.index.json"
    if index.exists():
        files = set(json.loads(index.read_text())["weight_map"].values())
        if not files:
            raise ValueError(f"Empty weight map in {index}")
    else:
        files = {"model.safetensors"}
    # Read only the header of each local shard to distinguish a real model from
    # a Git LFS pointer or a truncated download.
    from safetensors import safe_open
    for name in sorted(files):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(str(path))
        with safe_open(str(path), framework="np") as shard:
            if not shard.keys():
                raise ValueError(f"Empty shard: {path}")
    print(f"Model OK: {root} ({len(files)} shards)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BACKBONES, default=UI_TARS.key)
    parser.add_argument("--download", action="store_true", help="Fetch the selected public base model if missing")
    parser.add_argument("--interactive", action="store_true", help="Offer to fetch missing weights in a terminal")
    args = parser.parse_args()
    model = BACKBONES[args.model]
    try:
        check_model(model)
    except FileNotFoundError as exc:
        if not args.download and args.interactive and sys.stdin.isatty() and not model.path.exists():
            size = "17 GiB" if model == GUI_OWL else "31 GiB"
            args.download = input(f"Download {model.path.name} (~{size}) to {model.path}? [y/N] ").lower() in ("y", "yes")
        if not args.download:
            sys.exit(f"{exc}\nPlace the base model under {model.path} or run "
                     f"'MG_MODEL={model.key} bash mg_train/setup.sh'")
        from huggingface_hub import snapshot_download
        repo_id, revision = SOURCES[model.key]
        snapshot_download(repo_id=repo_id, revision=revision, local_dir=model.path, token=False, max_workers=4,
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja", "*.model"])
        check_model(model)
    model.child_env({})


if __name__ == "__main__":
    main()
