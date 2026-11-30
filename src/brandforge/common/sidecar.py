"""The JSON sidecar written beside every generated image (docs/02 §3.4).

Defined once, here, because two tickets meet on it: `gen/pipeline.py` writes it
and `eval/run.py` reads it. A sidecar records everything needed to reproduce the
image and to compare it against another mode on equal terms -- the prompt, the
seed, the sampler settings and the measured GPU seconds.

`prompt` is the canonical trigger-free text (the same string CLIPScore is
computed against, docs/02 §3.5); `prompt_sent` is what actually went to the
pipeline, which for LoRA modes carries the trigger. Keeping both means the
evaluator never has to guess which it is looking at.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MODES = ("base", "lora", "lora_lcm")


@dataclass(frozen=True)
class Sidecar:
    image: str                      # file name of the image, in the same directory
    prompt_id: str                  # id from prompts/{split}_{brand}.jsonl
    brand: str
    split: str                      # val | test
    mode: str                       # base | lora | lora_lcm
    prompt: str                     # trigger-free canonical text
    prompt_sent: str                # what the pipeline received
    negative_prompt: str
    seed: int
    steps: int
    cfg: float
    gpu_s: float
    attempt: int = 1                # 1-based; >1 only inside the regenerate loop
    adapter_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of {MODES}")

    def write(self, directory: Path) -> Path:
        path = Path(directory) / f"{Path(self.image).stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))
        return path

    @classmethod
    def read(cls, path: Path) -> Sidecar:
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        missing = known - set(raw) - {"attempt", "adapter_weights"}
        if missing:
            raise ValueError(f"{path} is missing sidecar fields: {sorted(missing)}")
        return cls(**{k: v for k, v in raw.items() if k in known})


def read_set(directory: Path) -> list[Sidecar]:
    """Every sidecar in a generated set directory, ordered by prompt id."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"no generated set at {directory}")
    cars = [Sidecar.read(p) for p in sorted(directory.glob("*.json"))]
    if not cars:
        raise ValueError(f"{directory} holds no sidecars")
    return sorted(cars, key=lambda s: (s.prompt_id, s.attempt))
