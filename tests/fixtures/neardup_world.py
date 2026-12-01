"""Training and generated images for the near-duplicate tests (docs/02 §3.10).

Each image is a shared noise texture under a distinct hue, and the training
hues and the generation hues come from opposite sides of the colour wheel. With
`PerceptualEmbedder`, that makes "near-duplicate" unambiguous by construction:
an augmented copy of a training image stays within 0.999 cosine of it, and an
ordinary generation is nowhere near any of them.

That is on purpose. These fixtures exercise the index, the threshold and the
flag rates; how well a *real* SigLIP separates a memorized generation from an
on-brand one is an empirical question the calibration answers at run time, not
something a fixture can assert.
"""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np
from PIL import Image

from brandforge.common.sidecar import Sidecar

SIDE = 64
TRAIN_HUES = (0.02, 0.09)       # start, step -- warm
GEN_HUES = (0.55, 0.04)         # start, step -- cool


def tinted(seed: int, hue: float, side: int = SIDE) -> Image.Image:
    """A textured image with a given hue: detailed, and identifiable after a crop."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(60, 210, (16, 16))
    gray = np.clip(
        np.kron(blocks, np.ones((side // 16, side // 16))) + rng.normal(0, 9, (side, side)), 0, 255
    )
    tint = np.array(colorsys.hsv_to_rgb(hue % 1.0, 0.85, 1.0))
    rgb = np.clip(np.stack([gray * t for t in tint], axis=-1), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def build_brand(root: Path, brand: str = "a", *, n_train: int = 6, hue_offset: float = 0.0) -> Path:
    """`brands/<brand>/train/` with `n_train` images, each its own hue."""
    train_dir = Path(root) / "brands" / brand / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    start, step = TRAIN_HUES
    for i in range(n_train):
        tinted(1000 + i, start + hue_offset + step * i).save(train_dir / f"train_{i:02d}.png")
    return train_dir


def write_set(
    directory: Path,
    brand: str,
    split: str,
    mode: str,
    *,
    n: int = 6,
    seed_offset: int = 0,
    hue_offset: float = 0.0,
    copies: dict[int, Path] | None = None,
) -> Path:
    """A generated set of `n` images; `copies` replaces image i with a file.

    A replaced image keeps an ordinary sidecar, which is the point: nothing
    downstream can tell it is a copy of a training image except the index.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    copies = copies or {}
    start, step = GEN_HUES
    for i in range(n):
        prompt_id = f"{split}_{brand}_{i:04d}"
        name = f"{prompt_id}.png"
        if i in copies:
            with Image.open(copies[i]) as source:
                source.convert("RGB").save(directory / name)
        else:
            tinted(9000 + seed_offset + i, start + hue_offset + step * i).save(directory / name)
        Sidecar(
            image=name, prompt_id=prompt_id, brand=brand, split=split, mode=mode,
            prompt=f"a {split} prompt {i}", prompt_sent=f"trg a {split} prompt {i}",
            negative_prompt="text", seed=500 + i, steps=30, cfg=6.0, gpu_s=1.0,
        ).write(directory)
    return directory


def build_world(
    root: Path,
    brand: str = "a",
    *,
    n_train: int = 6,
    n_val: int = 6,
    n_test: int = 8,
    hue_offset: float = 0.0,
    test_copies: dict[int, int] | None = None,
) -> Path:
    """Training images plus val/test sets for one brand; returns the gen dir.

    `test_copies` maps a test image index to a training image index, which is
    the memorization this check has to find.
    """
    from brandforge.eval.style import training_image_paths

    build_brand(root, brand, n_train=n_train, hue_offset=hue_offset)
    train = training_image_paths(brand, Path(root) / "brands")
    copies = {i: train[j % len(train)] for i, j in (test_copies or {}).items()}

    gen_dir = Path(root) / "runs" / "gen"
    write_set(gen_dir / f"val_{brand}_lora", brand, "val", "lora", n=n_val, hue_offset=hue_offset)
    write_set(gen_dir / f"test_{brand}_lora", brand, "test", "lora", n=n_test,
              seed_offset=100, hue_offset=hue_offset, copies=copies)
    write_set(gen_dir / f"test_{brand}_base", brand, "test", "base", n=n_test,
              seed_offset=200, hue_offset=hue_offset)
    return gen_dir
