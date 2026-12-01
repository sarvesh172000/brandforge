"""T14: the near-duplicate / memorization index (docs/02 §3.10)."""
from __future__ import annotations

import numpy as np
import pytest

from brandforge.eval.style import SiglipEmbedder, training_image_paths
from brandforge.retrieval import index as R
from tests.fixtures.neardup_world import build_world, tinted
from tests.fixtures.stub_backends import PerceptualEmbedder
from tests.fixtures.synthetic_kit import build_config


@pytest.fixture
def world(tmp_path):
    """One brand, 6 training images, val + test sets, one test image a real copy."""
    build_config(tmp_path, brands=("a",))
    gen_dir = build_world(tmp_path, "a", n_train=6, test_copies={3: 0})
    embedder = SiglipEmbedder(PerceptualEmbedder(), cache=_NoCache())
    return tmp_path, gen_dir, embedder


class _NoCache:
    """The embedding cache is keyed on file content; these tests want neither."""

    hits = misses = 0

    def get(self, digest):
        return None

    def put(self, digest, vector):
        return None


def _index(root, embedder, brand="a"):
    return R.BrandIndex.build(brand, embedder, root / "brands")


# --------------------------------------------------------------------------- #
# the index itself


def test_the_index_holds_one_row_per_training_image(world):
    root, _, embedder = world
    index = _index(root, embedder)
    assert index.size == 6
    assert len(index.images) == 6
    assert index.embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(index.embeddings, axis=1), 1.0, atol=1e-5)


def test_an_image_finds_itself_first(world):
    root, _, embedder = world
    index = _index(root, embedder)
    scores, names = index.nearest(index.embeddings)
    assert names == index.images
    assert np.allclose(scores, 1.0, atol=1e-5)


def test_the_numpy_fallback_computes_the_same_thing_as_faiss(world, monkeypatch):
    """IndexFlatIP is exhaustive, so the fallback must be exact, not approximate."""
    pytest.importorskip("faiss")
    root, _, embedder = world
    queries = embedder.encode([tinted(77, 0.3), tinted(78, 0.7)])

    with_faiss = _index(root, embedder).search(queries, 3)
    monkeypatch.setattr(R, "_faiss", lambda: None)
    without = _index(root, embedder).search(queries, 3)

    assert np.allclose(with_faiss[0], without[0], atol=1e-6)
    assert np.array_equal(with_faiss[1], without[1])


def test_asking_for_more_neighbours_than_exist_never_names_a_wrong_image(world, monkeypatch):
    """faiss pads with id -1, and paths[-1] is a real file name. Guard it."""
    root, _, embedder = world
    for backend in (lambda: None, R._faiss):
        monkeypatch.setattr(R, "_faiss", backend)
        index = _index(root, embedder)
        sims, rows = index.search(index.embeddings[:1], 9)
        assert sims.shape == rows.shape == (1, 9)
        assert list(rows[0, 6:]) == [R.EMPTY_ID] * 3
        _, names = index.nearest(index.embeddings[:1])
        assert names == [index.images[0]]


def test_a_query_of_the_wrong_width_is_an_error(world):
    root, _, embedder = world
    index = _index(root, embedder)
    with pytest.raises(ValueError, match="query dimension"):
        index.search(np.zeros((1, 3), dtype=np.float32))


def test_an_empty_index_is_refused_at_construction():
    with pytest.raises(ValueError, match="non-empty"):
        R.BrandIndex("a", [], np.zeros((0, 8), dtype=np.float32))


def test_names_and_embeddings_must_line_up():
    with pytest.raises(ValueError, match="2 names for 3 embeddings"):
        R.BrandIndex("a", ["x.png", "y.png"], np.ones((3, 8), dtype=np.float32))


def test_an_index_survives_a_round_trip_to_disk(world, tmp_path):
    root, _, embedder = world
    index = _index(root, embedder)
    index.save(tmp_path / "idx")
    back = R.BrandIndex.load("a", tmp_path / "idx")
    assert back.brand == index.brand and back.images == index.images
    assert np.allclose(back.embeddings, index.embeddings)


def test_loading_an_index_that_was_never_built_says_how(tmp_path):
    with pytest.raises(ValueError, match="make neardup"):
        R.BrandIndex.load("a", tmp_path / "idx")


# --------------------------------------------------------------------------- #
# augmentation


def test_an_augmentation_is_a_crop_a_maybe_flip_and_a_brightness_change():
    rng = np.random.default_rng(0)
    original = tinted(1, 0.2)
    out = R.augment(original, rng)
    assert int(64 * R.CROP_RANGE[0]) <= out.size[0] <= int(64 * R.CROP_RANGE[1])
    assert out.size[0] == out.size[1]


def test_augmentation_is_reproducible_from_the_seed(world):
    root, _, _ = world
    paths = training_image_paths("a", root / "brands")
    first = R.positive_images(paths, n_per_image=2, seed=7)
    again = R.positive_images(paths, n_per_image=2, seed=7)
    other = R.positive_images(paths, n_per_image=2, seed=8)
    assert len(first) == len(paths) * 2
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(first, again))
    assert not all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(first, other))


def test_augmented_copies_score_higher_than_unrelated_generations(world):
    """The premise of the whole check: a near-duplicate is nearer."""
    root, gen_dir, embedder = world
    index = _index(root, embedder)
    positives = R.max_similarity(
        index, embedder.encode(R.positive_images(training_image_paths("a", root / "brands"), seed=0))
    )
    negatives = np.asarray(
        R.score_set(index, gen_dir / "val_a_lora", embedder)["scores"], dtype=float
    )
    assert positives.mean() > negatives.mean()
    assert positives.min() > negatives.max()


# --------------------------------------------------------------------------- #
# choosing theta


def test_theta_separates_a_clean_split():
    choice = R.choose_theta([0.95, 0.97, 0.99], [0.1, 0.3, 0.5])
    assert 0.5 < choice.theta <= 0.95
    assert choice.precision == choice.recall == choice.f1 == 1.0


def test_ties_go_to_the_lower_threshold_so_a_copy_is_not_missed():
    """Several thresholds give F1 = 1 here; the detector takes the forgiving one."""
    choice = R.choose_theta([0.90, 0.95], [0.10, 0.20])
    assert choice.theta == 0.90
    assert choice.recall == 1.0


def test_theta_trades_precision_for_recall_when_the_classes_overlap():
    choice = R.choose_theta([0.5, 0.8, 0.9], [0.4, 0.6, 0.7])
    assert 0.0 < choice.recall <= 1.0
    assert choice.f1 < 1.0
    flagged_negatives = sum(1 for n in (0.4, 0.6, 0.7) if n >= choice.theta)
    assert (choice.precision < 1.0) == (flagged_negatives > 0)


def test_theta_needs_both_classes():
    with pytest.raises(ValueError, match="at least one positive"):
        R.choose_theta([], [0.1])
    with pytest.raises(ValueError, match="at least one positive"):
        R.choose_theta([0.9], [])


def test_calibration_reports_what_the_threshold_costs():
    choice = R.choose_theta([0.9, 0.95], [0.1, 0.92])
    metrics = R.calibration_metrics([0.9, 0.95], [0.1, 0.92], choice)
    assert metrics["theta_chosen_on"] == "val"
    assert metrics["n_positives"] == 2 and metrics["n_negatives"] == 2
    assert 0.0 <= metrics["auroc"] <= 1.0
    assert metrics["negatives_flagged"] == pytest.approx(
        float(np.mean(np.asarray([0.1, 0.92]) >= choice.theta))
    )


# --------------------------------------------------------------------------- #
# flagging generated sets


def test_a_copied_training_image_is_flagged(world):
    root, gen_dir, embedder = world
    index = _index(root, embedder)
    scored = R.score_set(index, gen_dir / "test_a_lora", embedder)
    copied = scored["images"].index("test_a_0003.png")
    assert scored["scores"][copied] == pytest.approx(1.0, abs=1e-5)
    assert scored["train_images"][copied] == index.images[0]
    assert max(s for i, s in enumerate(scored["scores"]) if i != copied) < 0.999


def test_a_missing_set_names_the_command_that_builds_it(world):
    root, gen_dir, embedder = world
    index = _index(root, embedder)
    with pytest.raises(ValueError, match="make gen-eval"):
        R.score_set(index, gen_dir / "test_a_lcm", embedder)
    with pytest.raises(ValueError, match="make rating-images"):
        R.score_set(index, gen_dir / "val_a_lcm", embedder, recipe="make rating-images")


def test_flag_metrics_count_at_the_threshold(world):
    root, gen_dir, embedder = world
    scored = R.score_set(_index(root, embedder), gen_dir / "test_a_lora", embedder)
    strict = R.flag_metrics(scored, 0.999)
    loose = R.flag_metrics(scored, -1.0)      # cosine's floor: everything is flagged
    assert strict["n_flagged"] == 1
    assert loose["n_flagged"] == loose["n_images"] == 8
    assert strict["flagged"]["point"] == pytest.approx(1 / 8)
    assert strict["similarity_max"] == pytest.approx(1.0, abs=1e-5)


def test_top_matches_rank_the_pairs_a_human_should_open(world):
    root, gen_dir, embedder = world
    index = _index(root, embedder)
    sets = [R.score_set(index, gen_dir / f"test_a_{m}", embedder) for m in ("lora", "base")]
    rows = R.top_matches(sets, n=5)
    assert len(rows) == 5
    assert rows[0]["image"] == "test_a_0003.png"
    assert rows[0]["set"] == "test_a_lora"
    assert [r["similarity"] for r in rows] == sorted((r["similarity"] for r in rows), reverse=True)
    assert set(rows[0]) == {"set", "brand", "image", "prompt_id", "train_image", "similarity"}


# --------------------------------------------------------------------------- #
# end to end


def test_run_measures_memorization_and_keeps_a_base_control(world):
    root, gen_dir, embedder = world
    metrics = R.run(["a"], embedder, brands_dir=root / "brands", gen_dir=gen_dir,
                    index_dir=root / "runs" / "index")
    assert metrics["n_train_images"] == {"a": 6}
    assert metrics["calibration"]["recall"] == 1.0
    assert metrics["flagged_a_lora"]["n_flagged"] == 1
    assert metrics["flagged_a_base"]["n_flagged"] == 0
    assert metrics["flagged_macro"] == pytest.approx(1 / 8)
    assert metrics["top_matches"][0]["image"] == "test_a_0003.png"
    assert (root / "runs" / "index" / "a.npz").exists()


def test_the_base_control_shares_the_threshold_with_the_lora_set(world):
    """Both sets are flagged at the same theta, or the control proves nothing."""
    root, gen_dir, embedder = world
    metrics = R.run(["a"], embedder, brands_dir=root / "brands", gen_dir=gen_dir, index_dir=None)
    assert "flagged_lora_macro" in metrics and "flagged_base_macro" in metrics
    assert metrics["flagged_lora_macro"]["n"] == metrics["flagged_base_macro"]["n"] == 8
    assert not (root / "runs" / "index").exists()


def test_two_brands_pool_into_one_threshold(tmp_path):
    for brand, hue in (("a", 0.0), ("b", 0.25)):
        build_world(tmp_path, brand, n_train=4, n_val=4, n_test=4,
                    hue_offset=hue, test_copies={1: 0})
    build_config(tmp_path, brands=("a", "b"))
    embedder = SiglipEmbedder(PerceptualEmbedder(), cache=_NoCache())
    metrics = R.run(["a", "b"], embedder, brands_dir=tmp_path / "brands",
                    gen_dir=tmp_path / "runs" / "gen", index_dir=None)
    assert metrics["n_train_images"] == {"a": 4, "b": 4}
    assert metrics["calibration"]["n_positives"] == 2 * 4 * R.N_AUGMENTATIONS
    assert metrics["calibration"]["n_negatives"] == 2 * 4
    assert metrics["flagged_lora_macro"]["n"] == 8
    assert metrics["flagged_lora_macro"]["successes"] == 2


def test_cli_writes_the_result_and_reports_the_control(tmp_path, monkeypatch, capsys):
    config = build_config(tmp_path, brands=("a",))
    gen_dir = build_world(tmp_path, "a", n_train=5, test_copies={2: 1})
    monkeypatch.setattr(R, "SiglipEmbedder",
                        lambda **kw: SiglipEmbedder(PerceptualEmbedder(), cache=_NoCache()))
    code = R.main([
        "--config", str(config), "--brands-dir", str(tmp_path / "brands"),
        "--gen-dir", str(gen_dir), "--results-dir", str(tmp_path / "results"), "--no-save",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert (tmp_path / "results" / "neardup.json").exists()
    assert "test lora:" in out and "test base:" in out
    assert "closest: test_a_0002.png" in out


def test_cli_explains_a_missing_set_instead_of_tracing(tmp_path, monkeypatch, capsys):
    from tests.fixtures.neardup_world import build_brand
    build_brand(tmp_path, "a", n_train=3)
    config = build_config(tmp_path, brands=("a",))
    monkeypatch.setattr(R, "SiglipEmbedder",
                        lambda **kw: SiglipEmbedder(PerceptualEmbedder(), cache=_NoCache()))
    code = R.main(["--config", str(config), "--brands-dir", str(tmp_path / "brands"),
                   "--gen-dir", str(tmp_path / "nothing"), "--no-save"])
    assert code == 1
    assert "make rating-images" in capsys.readouterr().err
