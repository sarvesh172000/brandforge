"""A tiny synthetic brand kit, built on demand rather than committed as binaries.

`build_kit()` writes a kit that passes every check in `brandforge.data.kit`.
Each test then breaks exactly one thing and asserts the matching finding, which
keeps the tests honest about which check caught what.

The images are deliberately detailed (coarse blocks plus fine noise): a flat or
smooth image would trip the upscale heuristic, and identical images would trip
the perceptual-hash duplicate check.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

SIDE = 1024
TRIGGER = "syn style"
PALETTE = [
    {"hex": "#204A7A", "weight": 0.35},
    {"hex": "#D4572A", "weight": 0.20},
    {"hex": "#EFE7D6", "weight": 0.30},
    {"hex": "#232323", "weight": 0.15},
]
PALETTE_WORDS = ["slate blue", "burnt orange", "bone", "near black"]


def photo_like(seed: int, side: int = SIDE) -> Image.Image:
    """An image with the detail profile of a real capture, unique per seed."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(40, 215, (16, 16))
    base = np.kron(blocks, np.ones((side // 16, side // 16)))
    fine = rng.normal(0, 9, (side, side))
    return Image.fromarray(np.clip(base + fine, 0, 255).astype(np.uint8)).convert("RGB")


def build_kit(
    root: Path,
    brand_id: str = "a",
    *,
    n_images: int = 3,
    display_name: str = "Northvale Run",
    trigger: str = TRIGGER,
    license_value: str = "own_photo",
    seed_offset: int = 0,
    side: int = SIDE,
) -> Path:
    """Write a complete, valid kit at `root/brands/<brand_id>/`. Returns its path."""
    brand_dir = root / "brands" / brand_id
    train_dir = brand_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    (brand_dir / "brand.yaml").write_text(
        yaml.safe_dump(
            {
                "id": brand_id,
                "display_name": display_name,
                "trigger": trigger,
                "industry": "retail_footwear",
                "palette": PALETTE,
                "palette_words": PALETTE_WORDS,
                "imagery_rules": ["product close-ups", "hard directional light"],
                "negative_rules": ["no text", "no logos", "no faces"],
                "default_negative_prompt": "text, watermark, logo, letters, blurry",
            },
            sort_keys=False,
        )
    )
    (brand_dir / "prompt_slots.yaml").write_text(
        yaml.safe_dump(
            {
                "subject": ["running shoe", "high-top sneaker"],
                "setting": ["wet asphalt", "concrete stairs"],
                "composition": ["low angle close-up", "side profile"],
                "lighting": ["hard directional light", "overcast soft light"],
            }
        )
    )

    names, captions, rows = [], [], []
    for i in range(n_images):
        name = f"img_{i:03d}.jpg"
        photo_like(seed_offset + i, side).save(train_dir / name, "JPEG", quality=95)
        names.append(name)
        captions.append({"file_name": name, "text": f"{trigger}, subject {i}, a setting, side profile, hard light"})
        rows.append(f"{name},camera,{license_value},A Photographer,shot in studio,2026-09-14")

    (train_dir / "metadata.jsonl").write_text("".join(json.dumps(c) + "\n" for c in captions))
    (brand_dir / "provenance.csv").write_text(
        "file_name,source,license,author,url_or_note,date_added\n" + "\n".join(rows) + "\n"
    )
    return brand_dir


def build_config(root: Path, *, gpu_usd_per_hour: float | None = 0.74, brands: tuple[str, ...] = ("a",)) -> Path:
    path = root / "configs" / "default.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"gpu_usd_per_hour": gpu_usd_per_hour, "brands": list(brands)}))
    return path


def build_project(root: Path, **kit_kwargs) -> tuple[Path, Path]:
    """A one-brand project that validates clean. Returns (brands_dir, config_path)."""
    build_kit(root, "a", **kit_kwargs)
    return root / "brands", build_config(root)
