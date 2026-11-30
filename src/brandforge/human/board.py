"""The brand board a rater judges against (docs/02 §3.6).

One PNG per brand: twelve training images, the palette as labelled swatches, and
the imagery and negative rules as text. A rater sees it beside every image, so
"on-brand" means the same thing on item 1 and item 120 and across all three
raters -- which is the only way Krippendorff's alpha measures agreement about
the brand rather than drift in what each rater remembered.

The board is built from the committed kit (`brands/<id>/brand.yaml` plus
`brands/<id>/train/`), so it cannot disagree with what the LoRA was trained on.
It is derived, not source: `make boards` rebuilds it.
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from brandforge.data.kit import BRANDS_DIR, BrandKit, discover_brands, load_kit

HUMAN_DIR = Path("human")
BOARD_IMAGES = 12          # docs/02 §3.6
BOARD_COLUMNS = 4
BOARD_WIDTH = 1200
THUMB = 270
GAP = 16
MARGIN = 28
SWATCH = 110
LINE_H = 24          # one wrapped rule line; the height estimate and the drawing share it
SECTION_H = 26       # a "should look like" / "should never contain" heading
INK = (26, 26, 26)
MUTED = (110, 110, 110)
PAPER = (250, 250, 248)
RULE = (218, 218, 214)


@dataclass(frozen=True)
class BoardSpec:
    """Per-brand inputs to a board, resolved from the kit before any drawing."""

    kit: BrandKit
    images: list[Path]

    @property
    def missing_images(self) -> int:
        return max(0, BOARD_IMAGES - len(self.images))


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    """A readable font without depending on a font file being installed.

    Pillow's bundled default scales since 10.1; `bold` only nudges the size,
    because the bundled face has no bold weight. A missing system font must not
    be the reason a rating session cannot start.
    """
    try:
        return ImageFont.load_default(size=size + (1 if bold else 0))
    except TypeError:  # pragma: no cover - Pillow < 10.1
        return ImageFont.load_default()


def board_spec(brand_id: str, brands_dir: Path = BRANDS_DIR, *, n_images: int = BOARD_IMAGES) -> BoardSpec:
    """Load the kit and pick the first `n_images` training images, by file name."""
    kit = load_kit(brand_id, brands_dir)
    train_dir = Path(brands_dir) / brand_id / "train"
    images = sorted(p for p in train_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        raise ValueError(
            f"brand {brand_id} has no training images in {train_dir}; a board without them tells a "
            "rater nothing. Add the kit images first (docs/03 §3) and run `make check-data`."
        )
    return BoardSpec(kit=kit, images=images[:n_images])


def _wrapped(lines: list[str], width: int) -> list[str]:
    return [w for line in lines for w in (textwrap.wrap(line, width=width) or [""])]


def _text_block(draw: ImageDraw.ImageDraw, x: int, y: int, lines: list[str], font, *, width: int) -> int:
    for wrapped in _wrapped(lines, width):
        draw.text((x, y), wrapped, font=font, fill=INK)
        y += LINE_H
    return y


def render_board(spec: BoardSpec) -> Image.Image:
    """Draw the board. Pure: same spec in, same pixels out."""
    kit = spec.kit
    rows = -(-len(spec.images) // BOARD_COLUMNS)
    title_h = 96
    grid_h = rows * (THUMB + GAP)
    palette_h = SWATCH + 56
    rule_chars = 120
    rule_lines = len(_wrapped([*kit.imagery_rules, *kit.negative_rules], rule_chars))
    # separator + two headings + the gap between the two lists + every rule line
    rules_h = 18 + 2 * SECTION_H + 10 + rule_lines * LINE_H
    # Draw onto a generous canvas and crop to the real content below: an estimate
    # that is a few pixels short silently clips the last negative rule, which is
    # the line a rater most needs ("no identifiable people").
    height = MARGIN * 2 + title_h + grid_h + palette_h + rules_h + 120

    board = Image.new("RGB", (BOARD_WIDTH, height), PAPER)
    draw = ImageDraw.Draw(board)
    big, mid, small = _font(30, bold=True), _font(19), _font(15)

    y = MARGIN
    draw.text((MARGIN, y), kit.display_name, font=big, fill=INK)
    y += 40
    draw.text((MARGIN, y), f"{kit.industry.replace('_', ' ')} - brand {kit.id}", font=mid, fill=MUTED)
    y += 30
    if spec.missing_images:
        draw.text(
            (MARGIN, y),
            f"note: {len(spec.images)} of {BOARD_IMAGES} reference images available",
            font=small,
            fill=MUTED,
        )
    y = MARGIN + title_h

    for i, path in enumerate(spec.images):
        col, row = i % BOARD_COLUMNS, i // BOARD_COLUMNS
        with Image.open(path) as src:
            thumb = src.convert("RGB")
            thumb.thumbnail((THUMB, THUMB))
            box = (MARGIN + col * (THUMB + GAP), y + row * (THUMB + GAP))
            board.paste(thumb, box)
    y += grid_h + 12

    draw.line((MARGIN, y, BOARD_WIDTH - MARGIN, y), fill=RULE, width=1)
    y += 18
    draw.text((MARGIN, y), "palette (target share of the frame)", font=mid, fill=MUTED)
    y += 28
    for i, (color, word) in enumerate(zip(kit.palette, kit.palette_words)):
        x = MARGIN + i * (SWATCH + GAP)
        draw.rectangle((x, y, x + SWATCH, y + SWATCH), fill=color.hex, outline=RULE)
        draw.text((x, y + SWATCH + 6), word, font=small, fill=INK)
        draw.text((x, y + SWATCH + 24), f"{color.hex}  {color.weight:.0%}", font=small, fill=MUTED)
    y += palette_h - 16

    draw.line((MARGIN, y, BOARD_WIDTH - MARGIN, y), fill=RULE, width=1)
    y += 18
    draw.text((MARGIN, y), "should look like", font=mid, fill=MUTED)
    y += 26
    y = _text_block(draw, MARGIN, y, [f"- {r}" for r in kit.imagery_rules], small, width=rule_chars)
    y += 10
    draw.text((MARGIN, y), "should never contain", font=mid, fill=MUTED)
    y += 26
    y = _text_block(draw, MARGIN, y, [f"- {r}" for r in kit.negative_rules], small, width=rule_chars)
    return board.crop((0, 0, BOARD_WIDTH, min(height, y + MARGIN)))


def board_path(brand_id: str, out_dir: Path = HUMAN_DIR) -> Path:
    return Path(out_dir) / f"brand_board_{brand_id}.png"


def build_board(
    brand_id: str,
    brands_dir: Path = BRANDS_DIR,
    out_dir: Path = HUMAN_DIR,
    *,
    n_images: int = BOARD_IMAGES,
) -> Path:
    spec = board_spec(brand_id, brands_dir, n_images=n_images)
    path = board_path(brand_id, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    render_board(spec).save(path)
    return path


def build_all(
    brands: list[str] | None = None,
    brands_dir: Path = BRANDS_DIR,
    out_dir: Path = HUMAN_DIR,
) -> dict[str, Path]:
    brands = brands if brands is not None else discover_brands(brands_dir)
    return {b: build_board(b, brands_dir, out_dir) for b in brands}


def load_boards(brands: list[str], out_dir: Path = HUMAN_DIR) -> dict[str, Path]:
    """Boards for a rating session, refusing to start if one is missing."""
    boards = {b: board_path(b, out_dir) for b in brands}
    missing = sorted(b for b, p in boards.items() if not p.exists())
    if missing:
        raise ValueError(f"no brand board for {missing}; run `make boards` first (T07)")
    return boards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the per-brand rating boards (docs/02 §3.6).")
    parser.add_argument("--brand", action="append", dest="brands", help="repeatable; default every brand")
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--out", type=Path, default=HUMAN_DIR)
    args = parser.parse_args(argv)
    try:
        for brand, path in build_all(args.brands, args.brands_dir, args.out).items():
            with Image.open(path) as img:
                print(f"brand {brand}: {path} ({img.width}x{img.height})")
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
