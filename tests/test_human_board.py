"""T07: the brand board a rater judges against (docs/02 §3.6).

The board is the rating instrument. If it omits the palette or renders the wrong
images, every human number downstream -- Krippendorff's alpha, the evaluator's
Spearman rho, the spot-check pass rate -- measures something other than the
brand it claims to.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from brandforge.human.board import (
    BOARD_IMAGES,
    BOARD_WIDTH,
    board_path,
    board_spec,
    build_all,
    build_board,
    load_boards,
    main,
    render_board,
)
from tests.fixtures.synthetic_kit import PALETTE, build_kit


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    return tuple(int(value[i : i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def test_board_renders_at_the_expected_width(tmp_path: Path) -> None:
    build_kit(tmp_path, "a", n_images=BOARD_IMAGES, side=256)
    path = build_board("a", tmp_path / "brands", tmp_path / "human")

    assert path == board_path("a", tmp_path / "human")
    with Image.open(path) as img:
        assert img.width == BOARD_WIDTH
        assert img.height > BOARD_WIDTH // 2


def test_board_shows_every_palette_colour(tmp_path: Path) -> None:
    """A swatch is a flat rectangle, so the exact brand RGB must be present."""
    build_kit(tmp_path, "a", n_images=4, side=256)
    with Image.open(build_board("a", tmp_path / "brands", tmp_path / "human")) as img:
        present = {c[1] for c in img.getcolors(maxcolors=1_000_000)}

    for color in PALETTE:
        assert _hex_to_rgb(color["hex"]) in present, f"{color['hex']} missing from the board"


def test_board_uses_at_most_twelve_images_in_file_name_order(tmp_path: Path) -> None:
    build_kit(tmp_path, "a", n_images=BOARD_IMAGES + 5, side=128)
    spec = board_spec("a", tmp_path / "brands")

    assert len(spec.images) == BOARD_IMAGES
    assert [p.name for p in spec.images] == [f"img_{i:03d}.jpg" for i in range(BOARD_IMAGES)]
    assert spec.missing_images == 0


def test_a_short_kit_still_renders_and_says_so(tmp_path: Path) -> None:
    """Early in the project a kit has 3 images, not 12; a rater should see that."""
    build_kit(tmp_path, "a", n_images=3, side=128)
    spec = board_spec("a", tmp_path / "brands")

    assert spec.missing_images == BOARD_IMAGES - 3
    assert render_board(spec).width == BOARD_WIDTH


def test_a_kit_with_no_images_is_refused(tmp_path: Path) -> None:
    build_kit(tmp_path, "a", n_images=2, side=128)
    for image in (tmp_path / "brands" / "a" / "train").glob("*.jpg"):
        image.unlink()

    with pytest.raises(ValueError, match="no training images"):
        board_spec("a", tmp_path / "brands")


def test_the_board_is_deterministic(tmp_path: Path) -> None:
    """Same kit, same pixels: a rebuilt board must not look different mid-study."""
    build_kit(tmp_path, "a", n_images=5, side=128)
    spec = board_spec("a", tmp_path / "brands")

    assert render_board(spec).tobytes() == render_board(spec).tobytes()


def test_build_all_covers_every_discovered_brand(tmp_path: Path) -> None:
    build_kit(tmp_path, "a", n_images=2, side=128)
    build_kit(tmp_path, "b", n_images=2, side=128, seed_offset=50, trigger="synb style")

    boards = build_all(None, tmp_path / "brands", tmp_path / "human")

    assert sorted(boards) == ["a", "b"]
    assert all(p.exists() for p in boards.values())


def test_load_boards_names_the_brand_whose_board_is_missing(tmp_path: Path) -> None:
    build_kit(tmp_path, "a", n_images=2, side=128)
    build_board("a", tmp_path / "brands", tmp_path / "human")

    assert load_boards(["a"], tmp_path / "human") == {"a": board_path("a", tmp_path / "human")}
    with pytest.raises(ValueError, match=r"\['b'\]"):
        load_boards(["a", "b"], tmp_path / "human")


def test_main_prints_each_board_and_reports_failure(tmp_path: Path, capsys) -> None:
    build_kit(tmp_path, "a", n_images=2, side=128)
    argv = ["--brands-dir", str(tmp_path / "brands"), "--out", str(tmp_path / "human")]

    assert main(argv) == 0
    assert "brand a" in capsys.readouterr().out

    with pytest.raises(ValueError, match="no brand.yaml"):
        board_spec("missing", tmp_path / "brands")
    assert main([*argv, "--brand", "missing"]) == 1
    assert "ERROR" in capsys.readouterr().err
