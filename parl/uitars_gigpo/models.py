"""Local backbones for the same online GiGPO algorithm."""

from dataclasses import dataclass
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class Backbone:
    key: str
    path: Path
    model_type: str
    dependencies: Path | None = None

    @property
    def name(self):
        return self.path.name.lower()

    def served_name(self, version):
        return f"{self.name}--{version}"

    def child_env(self, env):
        # Only vLLM and its matching learner need the Qwen3-VL Transformers build.
        env = dict(env)
        if self.dependencies:
            if not (self.dependencies / "transformers/models/qwen3_vl").is_dir():
                raise FileNotFoundError(f"Missing GUI-Owl Transformers installation: {self.dependencies}")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(self.dependencies), env.get("PYTHONPATH"))))
        return env


# Keep the original AutoDL layout. Other servers can override the data root.
PROJECT = Path(__file__).resolve().parents[1]
_DEFAULT_ROOT = Path("/root/autodl-tmp")
DATA_ROOT = Path(os.environ.get("PARL_DATA_ROOT") or (
    _DEFAULT_ROOT if os.path.isdir(_DEFAULT_ROOT) else PROJECT / ".local-data"
)).expanduser().absolute()
UI_TARS = Backbone("ui-tars", DATA_ROOT / "ui-tars/models/UI-TARS-1.5-7B", "qwen2_5_vl")
GUI_OWL = Backbone("gui-owl", DATA_ROOT / "gui-owl/GUI-Owl-1.5-8B-Instruct", "qwen3_vl",
                   DATA_ROOT / "gui-owl/.deps/transformers-4.57.1")
BACKBONES = {model.key: model for model in (UI_TARS, GUI_OWL)}


def processor_kwargs(model_type):
    # Keep the vLLM prompt and the replayed screenshot on the same patch grid.
    if model_type == GUI_OWL.model_type:
        return {"size": {"longest_edge": 3072000, "shortest_edge": 65536}}
    return {}


def check_parent(checkpoint, base_model):
    spec = json.loads((checkpoint / "batch.json").read_text())["spec"]
    if spec["policy_version"] != checkpoint.name or spec["base_model"] != str(base_model.resolve()):
        raise ValueError(f"Checkpoint {checkpoint} does not match the selected base model {base_model}")
