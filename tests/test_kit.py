"""T01: brand kit loader and validation.

Every test builds a kit that passes, breaks one thing, and asserts that the
matching check fired -- so a test failing names the check that regressed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from brandforge.data.kit import (
    LICENSE_ALLOW_LIST,
    MIN_SHORT_SIDE,
    UPSCALE_DETAIL_THRESHOLD,
    BrandKit,
    check_all,
    check_brand,
    detail_score,
    load_kit,
    main,
)
from tests.fixtures.synthetic_kit import SIDE, build_config, build_kit, build_project, photo_like


def kinds(findings, level=None):
    return {f.kind for f in findings if level is None or f.level == level}


def errors(findings):
    return [f for f in findings if f.level == "error"]


# --------------------------------------------------------------------------- #
# the happy path
# --------------------------------------------------------------------------- #
def test_valid_kit_has_no_errors(tmp_path):
    brands_dir, config = build_project(tmp_path)
    findings, metrics = check_all(brands_dir, config)
    assert errors(findings) == [], [str(f) for f in errors(findings)]
    assert metrics["images_per_brand"] == {"a": 3}
    assert metrics["images_per_brand_min"] == 3
    assert metrics["license_counts"] == {"own_photo": 3}


def test_load_kit_returns_the_parsed_schema(tmp_path):
    build_kit(tmp_path, "a")
    kit = load_kit("a", tmp_path / "brands")
    assert isinstance(kit, BrandKit)
    assert kit.trigger == "syn style"
    assert kit.palette_hex == ["#204A7A", "#D4572A", "#EFE7D6", "#232323"]


# --------------------------------------------------------------------------- #
# the four violations the ticket names
# --------------------------------------------------------------------------- #
def test_missing_provenance_row_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a")
    csv_path = brand_dir / "provenance.csv"
    lines = csv_path.read_text().splitlines()
    csv_path.write_text("\n".join(lines[:-1]) + "\n")  # drop the last image's row
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "provenance-missing" in kinds(findings, "error")


def test_change_me_display_name_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", display_name="CHANGE-ME")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "placeholder" in kinds(findings, "error")
    assert brand_dir.exists()


def test_null_gpu_price_fails(tmp_path):
    build_kit(tmp_path, "a")
    config = build_config(tmp_path, gpu_usd_per_hour=None)
    findings, _ = check_all(tmp_path / "brands", config)
    assert "config" in kinds(findings, "error")


def test_stray_file_in_train_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a")
    (brand_dir / "train" / "notes.txt").write_text("scratch")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "train-stray" in kinds(findings, "error")


# --------------------------------------------------------------------------- #
# hard rule 2: rights-cleared data only
# --------------------------------------------------------------------------- #
def test_license_outside_the_allow_list_fails(tmp_path):
    build_kit(tmp_path, "a", license_value="unsplash")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "license" in kinds(findings, "error")


@pytest.mark.parametrize("licence", LICENSE_ALLOW_LIST)
def test_every_allowed_license_passes(tmp_path, licence):
    build_kit(tmp_path, "a", license_value=licence, n_images=2)
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "license" not in kinds(findings, "error")


def test_missing_provenance_file_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a")
    (brand_dir / "provenance.csv").unlink()
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "no-provenance" in kinds(findings, "error")


def test_wrong_provenance_header_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a")
    (brand_dir / "provenance.csv").write_text("file_name,license\nimg_000.jpg,own_photo\n")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "provenance-header" in kinds(findings, "error")


@pytest.mark.parametrize("column", ["source", "author", "date_added"])
def test_empty_provenance_field_fails(tmp_path, column):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    path = brand_dir / "provenance.csv"
    header, row = path.read_text().splitlines()[:2]
    cells = dict(zip(header.split(","), row.split(",")))
    cells[column] = ""
    path.write_text(header + "\n" + ",".join(cells[c] for c in header.split(",")) + "\n")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "provenance-row" in kinds(findings, "error")


def test_malformed_date_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    path = brand_dir / "provenance.csv"
    path.write_text(path.read_text().replace("2026-09-14", "14/09/2026"))
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "provenance-row" in kinds(findings, "error")


# --------------------------------------------------------------------------- #
# captions
# --------------------------------------------------------------------------- #
def test_missing_caption_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a")
    path = brand_dir / "train" / "metadata.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "caption-missing" in kinds(findings, "error")


def test_caption_without_the_trigger_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    path = brand_dir / "train" / "metadata.jsonl"
    path.write_text(json.dumps({"file_name": "img_000.jpg", "text": "a red shoe on asphalt"}) + "\n")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "caption-trigger" in kinds(findings, "error")


def test_caption_for_an_absent_image_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    path = brand_dir / "train" / "metadata.jsonl"
    path.write_text(path.read_text() + json.dumps({"file_name": "ghost.jpg", "text": "syn style, ghost"}) + "\n")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "caption-orphan" in kinds(findings, "error")


def test_missing_metadata_file_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a")
    (brand_dir / "train" / "metadata.jsonl").unlink()
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "no-metadata" in kinds(findings, "error")


def test_unparseable_metadata_line_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    (brand_dir / "train" / "metadata.jsonl").write_text("{not json\n")
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "metadata-parse" in kinds(findings, "error")


# --------------------------------------------------------------------------- #
# images
# --------------------------------------------------------------------------- #
def test_image_below_min_resolution_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    small = MIN_SHORT_SIDE // 2
    photo_like(99, small).save(brand_dir / "train" / "img_000.jpg", "JPEG", quality=95)
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "resolution" in kinds(findings, "error")


def test_duplicate_images_fail(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=2)
    train = brand_dir / "train"
    # Same source image saved under both names: a perceptual-hash duplicate.
    photo_like(7).save(train / "img_000.jpg", "JPEG", quality=95)
    photo_like(7).save(train / "img_001.jpg", "JPEG", quality=95)
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "duplicate" in kinds(findings, "error")


def test_same_image_in_two_kits_fails(tmp_path):
    build_kit(tmp_path, "a", n_images=1, seed_offset=0)
    build_kit(tmp_path, "b", n_images=1, seed_offset=0, trigger="synb style")
    config = build_config(tmp_path, brands=("a", "b"))
    findings, _ = check_all(tmp_path / "brands", config)
    assert "cross-brand-duplicate" in kinds(findings, "error")


def test_upscaled_image_warns_but_does_not_fail(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    upscaled = photo_like(5, 256).resize((MIN_SHORT_SIDE, MIN_SHORT_SIDE), Image.BICUBIC)
    upscaled.save(brand_dir / "train" / "img_000.jpg", "JPEG", quality=95)
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "possibly-upscaled" in kinds(findings, "warning")
    assert "possibly-upscaled" not in kinds(findings, "error")


def test_detail_score_separates_genuine_from_upscaled():
    genuine = photo_like(1)
    upscaled = genuine.resize((256, 256), Image.LANCZOS).resize((SIDE, SIDE), Image.BICUBIC)
    assert detail_score(genuine) > UPSCALE_DETAIL_THRESHOLD
    assert detail_score(upscaled) < UPSCALE_DETAIL_THRESHOLD


def test_no_images_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    (brand_dir / "train" / "img_000.jpg").unlink()
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "no-images" in kinds(findings, "error")


def test_missing_train_dir_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    for child in (brand_dir / "train").iterdir():
        child.unlink()
    (brand_dir / "train").rmdir()
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "no-train-dir" in kinds(findings, "error")


# --------------------------------------------------------------------------- #
# brand.yaml schema
# --------------------------------------------------------------------------- #
def _write_brand_yaml(brand_dir: Path, **overrides):
    data = yaml.safe_load((brand_dir / "brand.yaml").read_text())
    data.update(overrides)
    (brand_dir / "brand.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


def test_palette_weights_must_sum_to_one(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    _write_brand_yaml(
        brand_dir,
        palette=[
            {"hex": "#111111", "weight": 0.1},
            {"hex": "#222222", "weight": 0.1},
            {"hex": "#333333", "weight": 0.1},
            {"hex": "#444444", "weight": 0.1},
        ],
    )
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "brand-yaml" in kinds(findings, "error")
    with pytest.raises(ValueError, match="sum to"):
        load_kit("a", tmp_path / "brands")


def test_too_few_palette_colors_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    _write_brand_yaml(
        brand_dir,
        palette=[{"hex": "#111111", "weight": 0.5}, {"hex": "#222222", "weight": 0.5}],
        palette_words=["one", "two"],
    )
    with pytest.raises(ValueError):
        load_kit("a", tmp_path / "brands")


def test_malformed_hex_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    _write_brand_yaml(
        brand_dir,
        palette=[
            {"hex": "0B3D91", "weight": 0.25},
            {"hex": "#FC3D21", "weight": 0.25},
            {"hex": "#F5F1E8", "weight": 0.25},
            {"hex": "#1B1B1B", "weight": 0.25},
        ],
    )
    with pytest.raises(ValueError, match="hex color"):
        load_kit("a", tmp_path / "brands")


def test_palette_words_length_must_match_palette(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    _write_brand_yaml(brand_dir, palette_words=["only", "two", "three", "four", "five"])
    with pytest.raises(ValueError, match="palette_words"):
        load_kit("a", tmp_path / "brands")


def test_id_must_match_directory(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    _write_brand_yaml(brand_dir, id="zzz")
    with pytest.raises(ValueError, match="declares id"):
        load_kit("a", tmp_path / "brands")


def test_load_kit_refuses_placeholders_by_default(tmp_path):
    build_kit(tmp_path, "a", n_images=1, display_name="CHANGE-ME")
    with pytest.raises(ValueError, match="placeholder"):
        load_kit("a", tmp_path / "brands")
    kit = load_kit("a", tmp_path / "brands", allow_placeholders=True)
    assert kit.display_name == "CHANGE-ME"


def test_missing_prompt_slots_fails(tmp_path):
    brand_dir = build_kit(tmp_path, "a", n_images=1)
    (brand_dir / "prompt_slots.yaml").unlink()
    findings, _ = check_brand("a", tmp_path / "brands")
    assert "no-prompt-slots" in kinds(findings, "error")


# --------------------------------------------------------------------------- #
# the CLI and kit_stats
# --------------------------------------------------------------------------- #
def test_cli_writes_kit_stats_on_success(tmp_path, monkeypatch, capsys):
    build_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    code = main(["--check"])
    assert code == 0
    assert "OK" in capsys.readouterr().out
    payload = json.loads((tmp_path / "results" / "kit_stats.json").read_text())
    assert payload["name"] == "kit_stats"
    assert payload["metrics"]["images_per_brand_min"] == 3
    assert "manifest" in payload


def test_cli_fails_and_writes_nothing_on_violation(tmp_path, monkeypatch, capsys):
    build_kit(tmp_path, "a", display_name="CHANGE-ME")
    build_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    code = main(["--check"])
    assert code == 1
    assert "FAIL" in capsys.readouterr().out
    # Numbers from an invalid kit are not results (hard rule 1).
    assert not (tmp_path / "results" / "kit_stats.json").exists()


def test_config_brand_without_a_kit_fails(tmp_path):
    build_kit(tmp_path, "a", n_images=1)
    config = build_config(tmp_path, brands=("a", "b"))
    findings, _ = check_all(tmp_path / "brands", config)
    assert "missing-brand" in kinds(findings, "error")
