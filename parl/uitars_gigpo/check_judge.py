"""Test the configured judge with synthetic images, without accessing recorded data."""

import argparse
from functools import partial
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from PIL import Image

from .advantages import call_judge
from .judge_retry import request_with_retry


def check(steps):
    if steps < 2:
        raise ValueError("Choose at least two frames")
    palette = {"red": "#ff0000", "green": "#00ff00", "blue": "#0000ff", "yellow": "#ffff00"}
    colors = []
    root = Path(__file__).resolve().parents[1] / "run"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        frames = []
        for t in range(1, steps + 1):
            color = random.choice([key for key in palette if key not in colors[-1:]])
            colors.append(color)
            path = Path(folder) / f"{t}.png"
            Image.new("RGB", (224, 224), palette[color]).save(path)
            frames.append((t, path))
        result = request_with_retry(
            partial(call_judge, screenshots=frames),
            '按步号辨认每张纯色图片。只返回 JSON 对象，字段 colors 是按顺序排列的英文小写颜色名数组。',
            {"allowed_colors": list(palette), "count": steps}, label="judge check",
        )
    if not isinstance(result, dict) or result.get("colors") != colors:
        raise ValueError(f"Unexpected multi-image response. Expected {colors}, received {result!r}")
    print(f"Judge OK ({steps} ordered images, JSON response)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2)
    check(parser.parse_args().steps)
