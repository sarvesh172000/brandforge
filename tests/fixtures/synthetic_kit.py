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


def slot_vocabularies(size: int) -> dict[str, list[str]]:
    """Synthetic slot values, `size` per slot.

    Zero-padded so that token-sequence matching is unambiguous: ["subject", "03"]
    must not match ["subject", "0"].
    """
    return {key: [f"{key} {i:02d}" for i in range(size)] for key in ("subject", "setting", "composition", "lighting")}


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
    slot_size: int = 2,
    captions: list[str] | None = None,
    palette: list[dict] | None = None,
    palette_words: list[str] | None = None,
) -> Path:
    """Write a complete, valid kit at `root/brands/<brand_id>/`. Returns its path."""
    brand_dir = root / "brands" / brand_id
    train_dir = brand_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    if captions is not None:
        # One image per caption, so a caller passing N captions gets all N written.
        n_images = len(captions)

    (brand_dir / "brand.yaml").write_text(
        yaml.safe_dump(
            {
                "id": brand_id,
                "display_name": display_name,
                "trigger": trigger,
                "industry": "retail_footwear",
                "palette": palette or PALETTE,
                "palette_words": palette_words or PALETTE_WORDS,
                "imagery_rules": ["product close-ups", "hard directional light"],
                "negative_rules": ["no text", "no logos", "no faces"],
                "default_negative_prompt": "text, watermark, logo, letters, blurry",
            },
            sort_keys=False,
        )
    )
    (brand_dir / "prompt_slots.yaml").write_text(yaml.safe_dump(slot_vocabularies(slot_size)))

    names, caption_rows, rows = [], [], []
    for i in range(n_images):
        name = f"img_{i:03d}.jpg"
        photo_like(seed_offset + i, side).save(train_dir / name, "JPEG", quality=95)
        names.append(name)
        text = captions[i] if captions else f"{trigger}, a photographed thing, somewhere, side profile, hard light"
        caption_rows.append({"file_name": name, "text": text})
        rows.append(f"{name},camera,{license_value},A Photographer,shot in studio,2026-09-14")

    (train_dir / "metadata.jsonl").write_text("".join(json.dumps(c) + "\n" for c in caption_rows))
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


def build_prompt_project(
    root: Path,
    *,
    brands: tuple[str, ...] = ("a",),
    slot_size: int = 12,
    n_val: int = 4,
    n_test: int = 10,
    captions: list[str] | None = None,
) -> tuple[Path, Path]:
    """A project whose vocabularies are wide enough to satisfy the headroom rule."""
    for brand_id in brands:
        build_kit(root, brand_id, n_images=2, slot_size=slot_size, captions=captions,
                  trigger=f"syn{brand_id} style", seed_offset=hash(brand_id) % 1000)
    config_path = build_config(root, brands=brands)
    config = yaml.safe_load(config_path.read_text())
    config["prompts"] = {"n_val": n_val, "n_test": n_test, "seeds_per_prompt": 3, "seed": 0}
    config_path.write_text(yaml.safe_dump(config))
    return root / "brands", config_path
