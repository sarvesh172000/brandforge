"""T13: the report reads results/*.json and never invents a number."""
from __future__ import annotations

import json

import pytest

from brandforge.report import build, writeup
from brandforge.report import numbers as N
from tests.fixtures.synthetic_results import (
    diff,
    full_payloads,
    make_image_sets,
    result,
    wilson,
    write_results,
)

BRANDS = ["a", "b"]


@pytest.fixture
def full(tmp_path):
    return N.Results.load(write_results(tmp_path / "results"))


@pytest.fixture
def empty(tmp_path):
    (tmp_path / "results").mkdir()
    return N.Results.load(tmp_path / "results")


# --------------------------------------------------------------------------- #
# loading


def test_params_file_is_not_a_result(full):
    """results/ also holds frozen inputs; only files with metrics are results."""
    assert "evaluator_params" in full.payloads
    assert "evaluator_params" not in full.names
    assert full.metrics("evaluator_params") is None


def test_dotted_get_is_none_safe(full):
    assert full.get("loop_a.accept_within_3.point") == pytest.approx(0.91)
    assert full.get("loop_a.nope.deeper") is None
    assert full.get("no_such_file.anything") is None
    assert full.get("loop_a.missing", default=3) == 3


def test_missing_results_dir_loads_empty(tmp_path):
    results = N.Results.load(tmp_path / "nowhere")
    assert results.names == []
    assert results.get("loop_a.accept_within_3.point") is None


def test_invalid_json_is_an_error_not_a_zero(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "loop_a.json").write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        N.Results.load(tmp_path / "results")


def test_brands_fall_back_to_the_files_present(full):
    assert full.brands(["b", "a"]) == ["b", "a"]        # configured order wins
    assert full.brands(None) == ["a", "b"]              # derived from result names


# --------------------------------------------------------------------------- #
# the consistency check


def test_consistent_results_warn_about_nothing(full):
    assert full.consistency_warnings() == []


def test_mixed_commits_dirty_trees_and_configs_are_flagged(tmp_path):
    payloads = full_payloads()
    payloads["loop_a"] = result("loop_a", {"accept_within_3": wilson(0.9)},
                                commit="b" * 40, dirty=True, config_hash="cfg1")
    results = N.Results.load(write_results(tmp_path / "results", payloads))
    text = " ".join(results.consistency_warnings())
    assert "2 different commits" in text
    assert "dirty working tree: loop_a" in text
    assert "2 different config hashes" in text


# --------------------------------------------------------------------------- #
# formatting


def test_missing_numbers_render_as_a_dash_not_a_zero():
    assert N.fmt_value(None) == N.MISSING
    assert N.fmt_ci(None) == N.MISSING
    assert N.fmt_ci({"low": 1, "high": 2}) == N.MISSING      # no point estimate
    assert N.fmt_pass_arrow(None, wilson(0.6), None) == N.MISSING


def test_rates_carry_their_interval():
    assert N.fmt_ci(wilson(0.62, low=0.55, high=0.69), scale=100, digits=0, unit="%") == "62% [55, 69]"
    assert N.fmt_value(0.0421, scale=100, digits=1, unit="%") == "4.2%"
    assert N.fmt_value(3.37, digits=1, unit="×") == "3.4×"
    assert N.fmt_value(diff(0.44, low=0.3, high=0.5), scale=100, digits=0, unit=" pts", sign=True) == "+44 pts"


def test_an_insignificant_gain_says_so():
    cell = N.fmt_pass_arrow(wilson(0.18), wilson(0.62),
                            diff(0.44, low=-0.02, high=0.60, significant=False))
    assert "18% → 62%" in cell
    assert "CI includes 0" in cell


def test_a_bare_float_formats_without_inventing_an_interval():
    assert N.fmt_ci(3.4, digits=1, unit="×") == "3.4×"


# --------------------------------------------------------------------------- #
# acceptance targets


def test_every_target_met_on_the_full_set(full):
    verdicts = N.evaluate_targets(full, BRANDS)
    assert [v.target for v in verdicts] == [f"B{i}" for i in range(1, 10)]
    assert N.target_summary(verdicts) == {"met": 9, "missed": 0, "unmeasured": 0}


def test_no_results_means_not_measured_never_missed(empty):
    verdicts = N.evaluate_targets(empty, BRANDS)
    assert N.target_summary(verdicts) == {"met": 0, "missed": 0, "unmeasured": 9}
    assert all(v.detail == N.MISSING for v in verdicts)


def _verdict(results, target_id):
    return next(v for v in N.evaluate_targets(results, BRANDS) if v.target == target_id)


def test_b1_needs_the_interval_to_exclude_zero_as_well_as_the_size(tmp_path):
    """A 44-point gain whose CI spans 0 is not a 44-point gain."""
    payloads = full_payloads()
    metrics = dict(payloads["lora_vs_base_a"]["metrics"])
    metrics["pass_diff"] = diff(0.44, low=-0.03, high=0.70, significant=False)
    payloads["lora_vs_base_a"] = result("lora_vs_base_a", metrics)
    verdict = _verdict(N.Results.load(write_results(tmp_path / "results", payloads)), "B1")
    assert verdict.status == "missed"
    assert "CI includes 0" in verdict.detail


def test_a_target_is_met_only_when_every_brand_meets_it(tmp_path):
    payloads = full_payloads()
    metrics = dict(payloads["loop_b"]["metrics"])
    metrics["accept_within_3"] = wilson(0.71)
    payloads["loop_b"] = result("loop_b", metrics)
    verdict = _verdict(N.Results.load(write_results(tmp_path / "results", payloads)), "B4")
    assert verdict.status == "missed"
    assert "a: 91%" in verdict.detail and "b: 71%" in verdict.detail


def test_one_brand_measured_is_not_a_verdict(tmp_path):
    payloads = {k: v for k, v in full_payloads().items() if k != "loop_b"}
    verdict = _verdict(N.Results.load(write_results(tmp_path / "results", payloads)), "B4")
    assert verdict.status == "unmeasured"
    assert "a: 91%" in verdict.detail      # what is known is still shown


def test_b5_asks_for_an_interval_not_a_number(tmp_path):
    payloads = full_payloads()
    for brand in BRANDS:
        metrics = dict(payloads[f"loop_{brand}"]["metrics"])
        metrics["gpu_s_per_accepted"] = 41.2       # a point with no CI
        payloads[f"loop_{brand}"] = result(f"loop_{brand}", metrics)
    assert _verdict(N.Results.load(write_results(tmp_path / "results", payloads)), "B5").status == "missed"


def test_b7_fails_if_either_half_fails(tmp_path):
    for key, value, expect in (("speedup_b1", 2.1, "missed"), ("pass_drop_points", 11.0, "missed")):
        payloads = full_payloads()
        metrics = dict(payloads["fast_path"]["metrics"])
        metrics[key] = value
        payloads["fast_path"] = result("fast_path", metrics)
        verdict = _verdict(N.Results.load(write_results(tmp_path / f"r_{key}", payloads)), "B7")
        assert verdict.status == expect, key
        assert "timed on brand a" in verdict.detail
        # A drop is shown as a negative change, so + always reads as better.
        assert "pass rate -" in verdict.detail or "pass rate +0.0" in verdict.detail


def test_b2_and_b8_are_upper_bounds(tmp_path):
    payloads = full_payloads()
    for brand in BRANDS:
        metrics = dict(payloads[f"lora_vs_base_{brand}"]["metrics"])
        metrics["clip_ratio_drop_pct"] = 4.4
        payloads[f"lora_vs_base_{brand}"] = result(f"lora_vs_base_{brand}", metrics)
    leak = dict(payloads["leakage"]["metrics"])
    leak["leakage_macro"] = 0.17
    payloads["leakage"] = result("leakage", leak)
    results = N.Results.load(write_results(tmp_path / "results", payloads))
    assert _verdict(results, "B2").status == "missed"
    assert _verdict(results, "B8").status == "missed"
    assert "17.0%" in _verdict(results, "B8").detail


# --------------------------------------------------------------------------- #
# tables


def test_readme_table_has_one_row_per_brand(full):
    lines = N.readme_table(full, BRANDS)
    assert lines[0].startswith("| Brand |")
    assert lines[2].startswith("| A |") and lines[3].startswith("| B |")
    assert "18% → 62% (+44 pts [33, 54])" in lines[2]


def test_the_brand_that_was_not_timed_says_so(full):
    """Latency is benchmarked on one brand; the other cell must not borrow it."""
    lines = N.readme_table(full, BRANDS)
    assert "3.4× / -4.2 pts" in lines[2]
    assert "not timed (benchmarked on a)" in lines[3]


def test_missing_report_names_the_command_for_each_gap(empty):
    gaps = dict(N.missing_report(empty, BRANDS))
    assert gaps["loop_a"] == "make loop"
    assert gaps["c2pa"] == "make sign"
    assert gaps["evaluator_agreement"] == "make calibrate"
    assert gaps["fast_path"] == "make fast-path"
    assert gaps["neardup"] == "make neardup"
    assert N.missing_report(N.Results.load("nope"), []) != []


def test_every_result_file_the_project_writes_names_its_command():
    """A result nobody can attribute to a command is a result nobody can
    reproduce, so `produced_by` has to cover every writer in the repo."""
    for name in ("kit_stats", "ckpt_selection_a", "scores_val_a_lora", "evaluator_agreement",
                 "lora_vs_base_macro", "loop_a", "spotcheck", "fast_path", "leakage",
                 "c2pa", "neardup"):
        assert N.produced_by(name) != "unknown", name
    assert N.produced_by("ckpt_selection_b") == "make select"


def test_nothing_is_missing_once_everything_has_run(full):
    assert N.missing_report(full, BRANDS) == []


# --------------------------------------------------------------------------- #
# README injection


def test_inject_replaces_only_the_marked_region():
    text = f"before\n{N.BEGIN_MARKER}\nold\n{N.END_MARKER}\nafter\n"
    out = N.inject(text, f"{N.BEGIN_MARKER}\nnew\n{N.END_MARKER}")
    assert out == f"before\n{N.BEGIN_MARKER}\nnew\n{N.END_MARKER}\nafter\n"


def test_inject_appends_when_the_markers_are_absent():
    out = N.inject("a readme\n", "BLOCK")
    assert out.endswith("BLOCK\n") and out.startswith("a readme")


def test_reversed_markers_are_an_error_not_a_silent_mangle():
    text = f"{N.END_MARKER}\n{N.BEGIN_MARKER}\n"
    with pytest.raises(ValueError, match="wrong order"):
        N.inject(text, "BLOCK")


def test_update_readme_is_idempotent_and_leaves_prose_alone(tmp_path, full):
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\nprose\n\n{N.BEGIN_MARKER}\n{N.END_MARKER}\n\n## Docs\n")
    N.update_readme(full, BRANDS, readme)
    once = readme.read_text()
    N.update_readme(full, BRANDS, readme)
    assert readme.read_text() == once
    assert "# Title" in once and "prose" in once and "## Docs" in once
    assert "9 met, 0 missed" in once
    assert once.count(N.BEGIN_MARKER) == 1


def test_an_empty_results_dir_produces_an_honest_readme_block(empty):
    block = "\n".join(N.results_section(empty, BRANDS))
    assert "No experiment has been run yet" in block
    assert "Not measured yet" in block
    assert "`make loop`" in block
    assert "not measured" in block


# --------------------------------------------------------------------------- #
# RESULTS.md


def test_results_md_lists_every_result_and_skips_the_params(full):
    text = build.results_md(full)
    assert "## loop_a" in text and "## c2pa" in text
    assert "## evaluator_params" not in text
    assert "| coverage | 1.0000 |" in text
    assert "accept_within_3.point" in text          # nested metrics are flattened
    assert "Do not edit by hand" in text


def test_results_md_says_so_when_there_is_nothing(empty):
    assert "holds no results yet" in build.results_md(empty)


# --------------------------------------------------------------------------- #
# resume numbers


def test_resume_numbers_format_and_scale(tmp_path, full):
    keys = tmp_path / "resume_keys.yaml"
    keys.write_text(
        "placeholders:\n"
        "  PASS_LORA: {file: lora_vs_base_macro, path: metrics.pass_lora.point, scale: 100, fmt: \"{:.0f}\"}\n"
        "  SPEARMAN:  {file: evaluator_agreement, path: metrics.spearman_heldout.point, fmt: \"{:.2f}\"}\n"
        "  N_RATED:   {file: evaluator_agreement, path: metrics.n_rated_images}\n"
    )
    out = build.resume_numbers(full, keys)
    assert out == {"PASS_LORA": "62", "SPEARMAN": "0.61", "N_RATED": "120"}


def test_a_missing_file_prints_the_command_that_would_fill_it(tmp_path, empty):
    keys = tmp_path / "resume_keys.yaml"
    keys.write_text("placeholders:\n  LOOP_ACCEPT: {file: loop_macro, path: metrics.accept_within_3.point}\n")
    value = build.resume_numbers(empty, keys)["LOOP_ACCEPT"]
    assert value.startswith("MISSING")
    assert "make loop" in value


def test_a_missing_key_is_distinguished_from_a_missing_file(tmp_path, full):
    keys = tmp_path / "resume_keys.yaml"
    keys.write_text("placeholders:\n  X: {file: c2pa, path: metrics.not_a_key}\n")
    assert build.resume_numbers(full, keys)["X"] == "MISSING (no key metrics.not_a_key in results/c2pa.json)"


def test_the_repos_own_resume_keys_all_resolve(full):
    """Every placeholder docs/07 promises must point at a key the code writes."""
    out = build.resume_numbers(full, "resume_keys.yaml")
    unresolved = {k: v for k, v in out.items() if v.startswith("MISSING")}
    assert unresolved == {}


# --------------------------------------------------------------------------- #
# WRITEUP.md


def test_the_writeup_has_every_section(full):
    text = writeup.render(full, BRANDS)
    for heading in ("## 1. The problem", "## 2. Design", "## 3. Results",
                    "## 4. Why the pass rate is not circular", "## 5. Limitations",
                    "## 6. Reproducing it", "## 7. Resume numbers"):
        assert heading in text
    assert "Do not edit by hand" in text


def test_the_writeup_reports_the_numbers_it_has(full):
    text = writeup.render(full, BRANDS, resume={"PASS_LORA": "62"})
    assert "9 met, 0 missed, 0 not measured" in text
    assert "ρ = 0.61 [0.42, 0.76]" in text
    assert "41.2 [38.4, 44.6]" in text
    assert "PASS_LORA" in text
    assert "2 image(s)" in text              # the spot-check's false accepts


def test_the_writeup_admits_an_empty_project(empty):
    text = writeup.render(empty, BRANDS, resume={"LOOP_ACCEPT": "MISSING (no results)"})
    assert "Nothing has been run yet" in text
    assert "not measured" in text
    assert "`make loop`" in text
    assert "no figure yet" in text
    # No table cell may hold a bare NaN or None: a blank number is an em dash.
    cells = [c.strip().lower() for line in text.splitlines() if line.startswith("|")
             for c in line.strip("|").split("|")]
    assert not {"nan", "none", "null", "0", "0.0"} & set(cells)


def test_a_low_alpha_is_explained_rather_than_buried(tmp_path):
    payloads = full_payloads()
    metrics = dict(payloads["evaluator_agreement"]["metrics"])
    metrics["krippendorff_alpha"] = 0.31
    payloads["evaluator_agreement"] = result("evaluator_agreement", metrics)
    text = writeup.render(N.Results.load(write_results(tmp_path / "results", payloads)), BRANDS)
    assert "α = 0.31 is low" in text
    assert "caps how high ρ can go" in text


def test_the_writeup_keeps_the_limitations_that_matter(full):
    text = writeup.render(full, BRANDS)
    for phrase in ("base weights are not", "development certificates", "signer_trusted: false",
                   "Three raters", "What the memorisation check does not cover"):
        assert phrase in text


def test_the_writeup_links_a_gallery_that_exists(tmp_path, full):
    figures = tmp_path / "figures"
    figures.mkdir()
    (figures / "gallery_a.png").write_bytes(b"png")
    text = writeup.render(full, BRANDS, figures_dir=figures)
    assert "![Brand A" in text
    assert "no figure yet" in text          # brand b still has none


# --------------------------------------------------------------------------- #
# the whole report


def test_build_report_writes_every_document(tmp_path, monkeypatch):
    write_results(tmp_path / "results")
    gen_dir, loop_dir = make_image_sets(tmp_path / "runs", "a")
    make_image_sets(tmp_path / "runs", "b")
    (tmp_path / "README.md").write_text(f"# R\n\n{N.BEGIN_MARKER}\n{N.END_MARKER}\n")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text("brands: [a, b]\n")

    report = build.build_report(
        results_dir=tmp_path / "results",
        config_path=tmp_path / "configs" / "default.yaml",
        keys_path="resume_keys.yaml",
        results_md_path=tmp_path / "RESULTS.md",
        readme_path=tmp_path / "README.md",
        writeup_path=tmp_path / "WRITEUP.md",
        figures_dir=tmp_path / "figures",
        gen_dir=gen_dir,
        loop_dir=loop_dir,
    )
    assert report["brands"] == ["a", "b"]
    assert (tmp_path / "RESULTS.md").exists()
    assert (tmp_path / "WRITEUP.md").exists()
    assert "9 met" in (tmp_path / "README.md").read_text()
    assert (tmp_path / "figures" / "gallery_a.png").exists()
    assert "![Brand A" in (tmp_path / "WRITEUP.md").read_text()


def test_build_report_survives_having_no_images(tmp_path):
    write_results(tmp_path / "results")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text("brands: [a]\n")
    report = build.build_report(
        results_dir=tmp_path / "results",
        config_path=tmp_path / "configs" / "default.yaml",
        results_md_path=tmp_path / "RESULTS.md",
        readme_path=tmp_path / "nope.md",
        writeup_path=tmp_path / "WRITEUP.md",
        figures_dir=tmp_path / "figures",
        gen_dir=tmp_path / "runs" / "gen",
        loop_dir=tmp_path / "runs" / "loop",
    )
    assert isinstance(report["figures"]["a"], str)
    assert "make gen-eval" in report["figures"]["a"]
    assert (tmp_path / "WRITEUP.md").exists()


def test_cli_resume_prints_every_placeholder(tmp_path, capsys, monkeypatch):
    write_results(tmp_path / "results")
    assert build.main(["--resume", "--results-dir", str(tmp_path / "results")]) == 0
    out = capsys.readouterr().out
    assert "PASS_LORA" in out and "C2PA_COVERAGE" in out


def test_cli_resume_without_keys_is_an_error(tmp_path, capsys):
    assert build.main(["--resume", "--results-dir", str(tmp_path), "--keys", str(tmp_path / "x.yaml")]) == 1
    assert "no placeholders" in capsys.readouterr().err


def test_cli_reports_how_far_along_the_project_is(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_results(tmp_path / "results")
    json.loads((tmp_path / "results" / "c2pa.json").read_text())      # sanity: real JSON
    assert build.main(["--no-galleries", "--results-dir", str(tmp_path / "results")]) == 0
    out = capsys.readouterr().out
    assert "wrote" in out
    assert "result file(s)" in out


def test_the_writeup_is_a_pure_function_of_the_results(full):
    """Rebuilding must be byte-identical, so a diff means a number moved."""
    assert writeup.render(full, BRANDS) == writeup.render(full, BRANDS)
    assert build.results_md(full) == build.results_md(full)


def test_the_writeup_reports_the_memorisation_check(full):
    text = writeup.render(full, BRANDS)
    assert "### 3.5 Memorisation" in text
    assert "θ = 0.9312" in text
    assert "1.5% [" in text                      # flagged, with its interval
    assert "Base-model control" in text
    assert "test_a_0042.png" in text
    assert "upper bound" in text


def test_the_writeup_says_the_memorisation_check_has_not_run(empty):
    text = writeup.render(empty, BRANDS)
    assert "Not measured yet (`make neardup`)" in text
    assert "Memorisation is implemented but not measured" in text


def test_a_dict_never_reaches_the_prose_as_a_dict(full):
    text = writeup.render(full, BRANDS)
    assert "a: 30, b: 30 training images" in text
    assert "{'a'" not in text and '{"a"' not in text
