"""The gallery figure: 4 test prompts x [base, LoRA, loop-accepted] (T13).

One figure per brand, and the only picture in the report that argues anything.
Two decisions make it evidence rather than decoration:

* **The prompts are drawn, not chosen.** A seeded sample of the prompt ids that
  exist in all three sources, with the ids and the seed written to
  `figures/gallery_<brand>.json`. Hand-picking four prompts out of 200 is how a
  gallery comes to show something the pass rate does not.
* **Base and LoRA must share a seed** (hard rule 5). A prompt whose two sets
  were generated from different seeds is dropped and reported as skipped,
  because side-by-side images that differ in the seed as well as the adapter
  show nothing about the adapter.

No scores are drawn on the figure. A composite printed under a thumbnail would
be a metric reaching a document without passing through `write_result()`, which
hard rule 1 does not allow. The labels carry provenance only -- prompt id, seed
and which attempt the loop delivered.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from brandforge.common.sidecar import Sidecar, read_set
from brandforge.data.kit import CONFIG_PATH, load_config
from brandforge.human.board import INK, PAPER, _font, _wrapped

GEN_DIR = Path("runs/gen")
LOOP_DIR = Path("runs/loop")
FIGURES_DIR = Path("figures")

N_PROMPTS = 4
CELL = 300           # thumbnail edge
LABEL_W = 230        # the prompt column on the left
GUTTER = 12
MARGIN = 20
HEADER_H = 34
CAPTION_H = 46
LINE_H = 16

#: column key -> (heading, where the images come from)
COLUMNS: tuple[tuple[str, str], ...] = (
    ("base", "Base SDXL (G0)"),
    ("lora", "+ brand LoRA (G1)"),
    ("loop", "Loop-accepted (G3)"),
)


@dataclass(frozen=True)
class Cell:
    mode: str
    image: Path
    seed: int
    attempt: int

    def as_dict(self) -> dict:
        return {"mode": self.mode, "image": str(self.image), "seed": self.seed, "attempt": self.attempt}


@dataclass(frozen=True)
class Row:
    prompt_id: str
    prompt: str
    cells: dict[str, Cell]

    def as_dict(self) -> dict:
        return {
            "prompt_id": self.prompt_id,
            "prompt": self.prompt,
            "cells": {k: c.as_dict() for k, c in self.cells.items()},
        }


@dataclass(frozen=True)
class GallerySpec:
    brand: str
    rows: list[Row]
    sources: dict[str, Path]
    seed: int
    skipped: dict[str, str]

    def as_dict(self) -> dict:
        return {
            "brand": self.brand,
            "selection_seed": self.seed,
            "n_prompts": len(self.rows),
            "sources": {k: str(v) for k, v in self.sources.items()},
            "prompt_ids": [r.prompt_id for r in self.rows],
            "rows": [r.as_dict() for r in self.rows],
            "skipped": self.skipped,
        }


def source_dirs(brand: str, *, gen_dir: Path = GEN_DIR, loop_dir: Path = LOOP_DIR) -> dict[str, Path]:
    return {
        "base": Path(gen_dir) / f"test_{brand}_base",
        "lora": Path(gen_dir) / f"test_{brand}_lora",
        "loop": Path(loop_dir) / brand / "accepted",
    }


_RECIPE = {"base": "make gen-eval", "lora": "make gen-eval", "loop": "make loop"}


def _by_prompt(directory: Path) -> dict[str, Sidecar]:
    """One sidecar per prompt id; the earliest attempt wins."""
    out: dict[str, Sidecar] = {}
    for car in read_set(directory):
        out.setdefault(car.prompt_id, car)
    return out


def collect(
    brand: str,
    *,
    gen_dir: Path = GEN_DIR,
    loop_dir: Path = LOOP_DIR,
    n_prompts: int = N_PROMPTS,
    seed: int = 0,
) -> GallerySpec:
    """Pick the prompts and resolve every image path, without opening a file."""
    sources = source_dirs(brand, gen_dir=gen_dir, loop_dir=loop_dir)
    sets: dict[str, dict[str, Sidecar]] = {}
    for key, directory in sources.items():
        if not directory.is_dir():
            raise ValueError(f"no images at {directory}. Run `{_RECIPE[key]}` first.")
        sets[key] = _by_prompt(directory)

    shared = sorted(set.intersection(*(set(s) for s in sets.values())))
    skipped: dict[str, str] = {}
    eligible = []
    for prompt_id in shared:
        base, lora = sets["base"][prompt_id], sets["lora"][prompt_id]
        if base.seed != lora.seed:
            skipped[prompt_id] = f"base seed {base.seed} != lora seed {lora.seed}"
            continue
        eligible.append(prompt_id)

    if not eligible:
        raise ValueError(
            f"brand {brand}: no prompt id appears in all three sets with a matched base/lora seed "
            f"({len(shared)} shared ids, {len(skipped)} seed mismatches)"
        )
    chosen = sorted(random.Random(f"{brand}:{seed}").sample(eligible, min(n_prompts, len(eligible))))

    rows = []
    for prompt_id in chosen:
        cells = {
            key: Cell(key, sources[key] / sets[key][prompt_id].image,
                      sets[key][prompt_id].seed, sets[key][prompt_id].attempt)
            for key, _ in COLUMNS
        }
        rows.append(Row(prompt_id, sets["lora"][prompt_id].prompt, cells))
    return GallerySpec(brand, rows, sources, seed, skipped)


def render(spec: GallerySpec) -> Image.Image:
    """Draw the grid. Pure: same spec and same files in, same pixels out."""
    width = MARGIN * 2 + LABEL_W + len(COLUMNS) * (CELL + GUTTER) - GUTTER
    height = MARGIN * 2 + HEADER_H + len(spec.rows) * (CELL + GUTTER) - GUTTER + CAPTION_H
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)

    title = _font(15, bold=True)
    heading = _font(12, bold=True)
    body = _font(11)

    # ASCII only in the figure: Pillow's bundled font has no em dash and draws a
    # tofu box for one, which is the sort of detail a reader notices first.
    draw.text((MARGIN, MARGIN), f"Brand {spec.brand.upper()}: same prompt, same seed, three pipelines",
              font=title, fill=INK)
    x0 = MARGIN + LABEL_W
    for i, (_, label) in enumerate(COLUMNS):
        draw.text((x0 + i * (CELL + GUTTER), MARGIN + HEADER_H - 16), label, font=heading, fill=INK)

    top = MARGIN + HEADER_H
    for r, row in enumerate(spec.rows):
        y = top + r * (CELL + GUTTER)
        lines = [row.prompt_id, ""] + _wrapped([row.prompt], width=32)
        lines += ["", f"seed {row.cells['base'].seed}"]
        attempt = row.cells["loop"].attempt
        lines.append(f"delivered on attempt {attempt}")
        ty = y
        for line in lines:
            draw.text((MARGIN, ty), line, font=body, fill=INK)
            ty += LINE_H
        for i, (key, _) in enumerate(COLUMNS):
            box = (x0 + i * (CELL + GUTTER), y)
            with Image.open(row.cells[key].image) as im:
                # `contain`, not `thumbnail`: the latter only ever shrinks, so a
                # small image would sit in the corner of its cell and the three
                # columns would no longer be the same size as each other.
                thumb = ImageOps.contain(im.convert("RGB"), (CELL, CELL))
            canvas.paste(thumb, (box[0] + (CELL - thumb.width) // 2,
                                 box[1] + (CELL - thumb.height) // 2))
            draw.rectangle([box, (box[0] + CELL - 1, box[1] + CELL - 1)], outline=INK)

    caption = (
        f"Drawn: {len(spec.rows)} of the test prompts present in all three sets, "
        f"sampled with seed {spec.seed}; ids in figures/gallery_{spec.brand}.json. "
        "No scores are shown here - those live in results/*.json."
    )
    cy = height - MARGIN - CAPTION_H + 12
    for line in _wrapped([caption], width=130):
        draw.text((MARGIN, cy), line, font=body, fill=INK)
        cy += LINE_H
    return canvas


def build(
    brand: str,
    *,
    gen_dir: Path = GEN_DIR,
    loop_dir: Path = LOOP_DIR,
    out_dir: Path = FIGURES_DIR,
    n_prompts: int = N_PROMPTS,
    seed: int = 0,
) -> tuple[Path, Path]:
    """Write `figures/gallery_<brand>.png` and the sidecar naming what it shows."""
    spec = collect(brand, gen_dir=gen_dir, loop_dir=loop_dir, n_prompts=n_prompts, seed=seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"gallery_{brand}.png"
    meta = out_dir / f"gallery_{brand}.json"
    render(spec).save(png)
    meta.write_text(json.dumps(spec.as_dict(), indent=2, ensure_ascii=False))
    return png, meta


def build_all(brands: Sequence[str], **kwargs) -> dict[str, tuple[Path, Path] | str]:
    """Every brand that can be rendered; the reason, for every brand that cannot.

    A missing loop directory for one brand must not cost the other brand its
    figure, and `make report` keeps going either way.
    """
    out: dict[str, tuple[Path, Path] | str] = {}
    for brand in brands:
        try:
            out[brand] = build(brand, **kwargs)
        except ValueError as exc:
            out[brand] = str(exc)
    return out


def figure_paths(brands: Sequence[str], out_dir: Path = FIGURES_DIR) -> list[Path]:
    return [p for b in brands if (p := Path(out_dir) / f"gallery_{b}.png").exists()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gallery figure per brand (T13, docs/05).")
    parser.add_argument("--brand", help="one brand; default every configured brand")
    parser.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    parser.add_argument("--loop-dir", type=Path, default=LOOP_DIR)
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    parser.add_argument("--n-prompts", type=int, default=N_PROMPTS)
    parser.add_argument("--seed", type=int, default=0, help="prompt-selection seed")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)

    brands = [args.brand] if args.brand else (load_config(args.config).get("brands") or [])
    if not brands:
        print("ERROR no brands configured", file=sys.stderr)
        return 1

    built = build_all(brands, gen_dir=args.gen_dir, loop_dir=args.loop_dir,
                      out_dir=args.out, n_prompts=args.n_prompts, seed=args.seed)
    failures = 0
    for brand, outcome in built.items():
        if isinstance(outcome, str):
            print(f"brand {brand}: SKIPPED — {outcome}", file=sys.stderr)
            failures += 1
        else:
            png, meta = outcome
            print(f"brand {brand}: wrote {png} and {meta}")
    return 1 if failures == len(built) else 0


if __name__ == "__main__":
    sys.exit(main())
