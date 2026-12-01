"""T13: the gallery figure shows a drawn sample, matched on seed, with no scores."""
from __future__ import annotations

import json

import pytest
from PIL import Image

from brandforge.report import gallery
from tests.fixtures.synthetic_results import make_image_sets


def test_collect_draws_from_the_three_way_intersection(tmp_path):
    """Only 4 of 6 prompts were delivered by the loop, so only those are eligible."""
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=6, loop_prompts=4)
    spec = gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir)
    assert [r.prompt_id for r in spec.rows] == [f"test_a_{i:04d}" for i in range(4)]
    assert spec.skipped == {}
    assert set(spec.rows[0].cells) == {"base", "lora", "loop"}


def test_the_sample_is_seeded_and_reproducible(tmp_path):
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=12)
    first = gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir, seed=1)
    again = gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir, seed=1)
    other = gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir, seed=2)
    ids = [r.prompt_id for r in first.rows]
    assert ids == [r.prompt_id for r in again.rows]
    assert len(ids) == gallery.N_PROMPTS == 4
    assert ids != [r.prompt_id for r in other.rows]     # the seed actually chooses


def test_a_seed_mismatch_between_base_and_lora_is_refused(tmp_path):
    """Hard rule 5: side by side means same prompt and same seed, or nothing."""
    bad = ("test_a_0000", "test_a_0001")
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=6, seed_mismatch=bad)
    spec = gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir)
    assert set(spec.skipped) == set(bad)
    assert "base seed 1000 != lora seed 1007" in spec.skipped["test_a_0000"]
    assert not {r.prompt_id for r in spec.rows} & set(bad)


def test_all_seeds_mismatched_is_an_error_not_an_empty_figure(tmp_path):
    ids = tuple(f"test_a_{i:04d}" for i in range(4))
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=4, seed_mismatch=ids)
    with pytest.raises(ValueError, match="matched base/lora seed"):
        gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir)


@pytest.mark.parametrize("drop, recipe", [("gen/test_a_lora", "make gen-eval"), ("loop/a/accepted", "make loop")])
def test_a_missing_source_names_the_command(tmp_path, drop, recipe):
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=4)
    target = tmp_path / drop
    for path in sorted(target.iterdir()):
        path.unlink()
    target.rmdir()
    with pytest.raises(ValueError, match=recipe):
        gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir)


def test_the_loop_column_keeps_the_attempt_it_was_delivered_on(tmp_path):
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=6)
    spec = gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir)
    attempts = {r.cells["loop"].attempt for r in spec.rows}
    assert attempts <= {1, 2, 3} and attempts != {1}
    for row in spec.rows:
        assert row.cells["base"].seed == row.cells["lora"].seed


def test_render_lays_out_one_row_per_prompt_and_three_columns(tmp_path):
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=6)
    spec = gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir)
    image = gallery.render(spec)
    expected_w = gallery.MARGIN * 2 + gallery.LABEL_W + 3 * (gallery.CELL + gallery.GUTTER) - gallery.GUTTER
    assert image.size[0] == expected_w
    assert image.size[1] > len(spec.rows) * gallery.CELL
    assert image.mode == "RGB"


def test_build_writes_the_figure_and_an_audit_trail(tmp_path):
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=8)
    png, meta = gallery.build("a", gen_dir=gen_dir, loop_dir=loop_dir,
                              out_dir=tmp_path / "figures", seed=3)
    with Image.open(png) as im:
        assert im.size[0] > gallery.CELL
    record = json.loads(meta.read_text())
    assert record["brand"] == "a"
    assert record["selection_seed"] == 3
    assert len(record["prompt_ids"]) == 4
    assert record["sources"]["loop"].endswith("accepted")
    # Provenance only: a composite score on the figure would be a metric reaching
    # a document without passing through write_result() (hard rule 1).
    assert "composite" not in meta.read_text()
    assert all({"mode", "image", "seed", "attempt"} == set(c) for c in record["rows"][0]["cells"].values())


def test_build_all_reports_the_reason_one_brand_has_no_figure(tmp_path):
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=5)
    built = gallery.build_all(["a", "b"], gen_dir=gen_dir, loop_dir=loop_dir,
                              out_dir=tmp_path / "figures")
    assert isinstance(built["a"], tuple)
    assert isinstance(built["b"], str) and "make gen-eval" in built["b"]
    assert gallery.figure_paths(["a", "b"], tmp_path / "figures") == [tmp_path / "figures" / "gallery_a.png"]


def test_cli_builds_what_it_can_and_explains_the_rest(tmp_path, capsys):
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=5)
    config = tmp_path / "default.yaml"
    config.write_text("brands: [a, b]\n")
    code = gallery.main(["--gen-dir", str(gen_dir), "--loop-dir", str(loop_dir),
                         "--out", str(tmp_path / "figures"), "--config", str(config)])
    captured = capsys.readouterr()
    assert code == 0                                  # one brand worked
    assert "brand a: wrote" in captured.out
    assert "brand b: SKIPPED" in captured.err


def test_cli_fails_when_no_brand_can_be_built(tmp_path, capsys):
    config = tmp_path / "default.yaml"
    config.write_text("brands: [a]\n")
    code = gallery.main(["--gen-dir", str(tmp_path / "gen"), "--loop-dir", str(tmp_path / "loop"),
                         "--out", str(tmp_path / "figures"), "--config", str(config)])
    assert code == 1
    assert "SKIPPED" in capsys.readouterr().err


def test_small_images_are_scaled_up_to_fill_their_cell(tmp_path):
    """The fixture images are 48px; three columns must still be the same size."""
    gen_dir, loop_dir = make_image_sets(tmp_path, "a", n_prompts=5)
    spec = gallery.collect("a", gen_dir=gen_dir, loop_dir=loop_dir)
    image = gallery.render(spec)
    centre_x = gallery.MARGIN + gallery.LABEL_W + gallery.CELL // 2
    centre_y = gallery.MARGIN + gallery.HEADER_H + gallery.CELL // 2
    assert image.getpixel((centre_x, centre_y)) != gallery.PAPER
    # the cell's far corner is inside the image too, not bare paper
    near_edge = (gallery.MARGIN + gallery.LABEL_W + gallery.CELL - 4,
                 gallery.MARGIN + gallery.HEADER_H + gallery.CELL - 4)
    assert image.getpixel(near_edge) != gallery.PAPER
