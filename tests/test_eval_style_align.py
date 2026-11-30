"""T05: style similarity, leakage and prompt alignment (docs/02 §3.5)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from brandforge.eval.align import CLIP_TOKEN_LIMIT, ClipScorer, normalize, strip_trigger
from brandforge.eval.style import (
    EmbeddingCache,
    SiglipEmbedder,
    brand_centroids,
    centroid,
    cosine,
    file_digest,
    l2_normalize,
    style_scores,
    training_image_paths,
)
from tests.fixtures.stub_backends import StubClipScorer, StubEmbedder


def solid(rgb, side=64):
    return Image.new("RGB", (side, side), rgb)


# --------------------------------------------------------------------------- #
# centroid maths
# --------------------------------------------------------------------------- #
def test_l2_normalize_gives_unit_rows():
    x = np.array([[3.0, 4.0], [5.0, 12.0]])
    out = l2_normalize(x)
    assert np.allclose(np.linalg.norm(out, axis=-1), 1.0)


def test_l2_normalize_survives_a_zero_vector():
    out = l2_normalize(np.zeros((1, 4)))
    assert np.isfinite(out).all()


def test_centroid_is_a_unit_vector():
    rng = np.random.default_rng(0)
    emb = l2_normalize(rng.normal(size=(10, 8)))
    c = centroid(emb)
    assert c.shape == (8,)
    assert np.linalg.norm(c) == pytest.approx(1.0)


def test_centroid_of_identical_vectors_is_that_vector():
    v = l2_normalize(np.array([[1.0, 2.0, 3.0]]))
    assert np.allclose(centroid(np.repeat(v, 5, axis=0)), v[0])


def test_centroid_rejects_an_empty_set():
    with pytest.raises(ValueError, match="non-empty"):
        centroid(np.zeros((0, 4)))


def test_cosine_of_a_vector_with_itself_is_one():
    v = l2_normalize(np.array([[0.3, -0.5, 0.8]]))
    assert cosine(v, v[0])[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# style scores and leakage
# --------------------------------------------------------------------------- #
def _two_brand_centroids():
    embedder = SiglipEmbedder(encode_fn=StubEmbedder())
    a = embedder.encode([solid((200, 30, 30)), solid((190, 40, 25))])
    b = embedder.encode([solid((30, 60, 200)), solid((25, 70, 190))])
    return embedder, {"a": centroid(a), "b": centroid(b)}


def test_image_scores_higher_against_its_own_brand():
    embedder, centroids = _two_brand_centroids()
    emb = embedder.encode([solid((205, 35, 28))])[0]
    scores = style_scores(emb, centroids, "a")
    assert scores["style"] > scores["style_other"]
    assert scores["style_nearest_brand"] == "a"
    assert not scores["style_is_leak"]


def test_leakage_is_flagged_when_the_other_brand_is_nearer():
    """A 'brand a' image that actually looks like brand b is what B8 counts."""
    embedder, centroids = _two_brand_centroids()
    emb = embedder.encode([solid((28, 65, 195))])[0]
    scores = style_scores(emb, centroids, "a")
    assert scores["style_other"] > scores["style"]
    assert scores["style_nearest_brand"] == "b"
    assert scores["style_is_leak"]


def test_style_other_is_nan_for_a_single_brand():
    embedder, centroids = _two_brand_centroids()
    emb = embedder.encode([solid((200, 30, 30))])[0]
    scores = style_scores(emb, {"a": centroids["a"]}, "a")
    assert np.isnan(scores["style_other"])


def test_style_scores_rejects_an_unknown_brand():
    embedder, centroids = _two_brand_centroids()
    emb = embedder.encode([solid((200, 30, 30))])[0]
    with pytest.raises(ValueError, match="no centroid"):
        style_scores(emb, centroids, "zzz")


def test_encode_returns_unit_rows():
    embedder = SiglipEmbedder(encode_fn=StubEmbedder())
    emb = embedder.encode([solid((10, 200, 90)), solid((200, 10, 10))])
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0)


def test_encode_rejects_an_empty_list():
    with pytest.raises(ValueError, match="at least one image"):
        SiglipEmbedder(encode_fn=StubEmbedder()).encode([])


# --------------------------------------------------------------------------- #
# the embedding cache
# --------------------------------------------------------------------------- #
def test_cache_avoids_a_second_encode(tmp_path):
    stub = StubEmbedder()
    cache = EmbeddingCache(tmp_path / "cache", model_name="test/model")
    embedder = SiglipEmbedder(encode_fn=stub, cache=cache)
    paths = []
    for i, rgb in enumerate([(200, 30, 30), (30, 200, 30)]):
        p = tmp_path / f"im_{i}.png"
        solid(rgb).save(p)
        paths.append(p)

    first = embedder.encode_paths(paths)
    assert stub.calls == 1 and cache.misses == 2
    second = embedder.encode_paths(paths)
    assert stub.calls == 1, "second pass must be served entirely from the cache"
    assert np.allclose(first, second)


def test_cache_is_keyed_on_content_not_path(tmp_path):
    stub = StubEmbedder()
    cache = EmbeddingCache(tmp_path / "cache", model_name="test/model")
    embedder = SiglipEmbedder(encode_fn=stub, cache=cache)
    first = tmp_path / "a.png"
    solid((120, 60, 180)).save(first)
    embedder.encode_paths([first])

    renamed = tmp_path / "renamed.png"
    first.rename(renamed)
    embedder.encode_paths([renamed])
    assert stub.calls == 1, "the same bytes under a new name must hit the cache"


def test_cache_separates_models(tmp_path):
    one = EmbeddingCache(tmp_path / "cache", model_name="model/one")
    two = EmbeddingCache(tmp_path / "cache", model_name="model/two")
    assert one.directory != two.directory


def test_file_digest_matches_for_identical_bytes(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    solid((1, 2, 3)).save(a)
    solid((1, 2, 3)).save(b)
    assert file_digest(a) == file_digest(b)


# --------------------------------------------------------------------------- #
# brand centroids read only training images
# --------------------------------------------------------------------------- #
def test_brand_centroids_use_the_training_folder(tmp_path):
    from tests.fixtures.synthetic_kit import build_kit

    build_kit(tmp_path, "a", n_images=3, side=128)
    build_kit(tmp_path, "b", n_images=3, side=128, seed_offset=500, trigger="synb style")
    embedder = SiglipEmbedder(encode_fn=StubEmbedder(), cache=EmbeddingCache(tmp_path / "c", "m"))
    centroids = brand_centroids(["a", "b"], embedder, tmp_path / "brands")
    assert set(centroids) == {"a", "b"}
    assert all(np.linalg.norm(c) == pytest.approx(1.0) for c in centroids.values())
    assert len(training_image_paths("a", tmp_path / "brands")) == 3


def test_brand_centroids_fail_loudly_without_training_images(tmp_path):
    (tmp_path / "brands" / "a").mkdir(parents=True)
    embedder = SiglipEmbedder(encode_fn=StubEmbedder())
    with pytest.raises(ValueError, match="no training images"):
        brand_centroids(["a"], embedder, tmp_path / "brands")


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #
def test_strip_trigger_removes_the_token():
    assert strip_trigger("bfa style, red shoe, wet asphalt", "bfa style") == "red shoe, wet asphalt"


def test_strip_trigger_is_case_insensitive_and_position_independent():
    assert strip_trigger("red shoe, BFA Style, asphalt", "bfa style") == "red shoe, asphalt"


def test_strip_trigger_leaves_a_clean_prompt_alone():
    text = "red shoe, wet asphalt, low angle"
    assert strip_trigger(text, "bfa style") == text


def test_strip_trigger_does_not_touch_similar_words():
    """'style' alone is a legitimate prompt word; only the full trigger goes."""
    assert strip_trigger("shoe, style of the street, asphalt", "bfa style") == "shoe, style of the street, asphalt"


def test_normalize_divides_by_the_base_median():
    assert normalize(30.0, 25.0) == pytest.approx(1.2)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_normalize_rejects_a_useless_base_median(bad):
    with pytest.raises(ValueError, match="positive finite"):
        normalize(30.0, bad)


def test_clip_scorer_uses_the_injected_function():
    stub = StubClipScorer(per_prompt={"red shoe": 31.0})
    scorer = ClipScorer(score_fn=stub)
    assert scorer.score([solid((1, 1, 1))], ["red shoe"]) == [31.0]
    assert stub.seen == ["red shoe"]


def test_clip_scorer_requires_matching_lengths():
    scorer = ClipScorer(score_fn=StubClipScorer())
    with pytest.raises(ValueError, match="against"):
        scorer.score([solid((1, 1, 1))], ["a", "b"])


def test_clip_token_limit_is_documented():
    """docs/06 §4: CLIP truncates at 77 tokens, so prompts must stay short."""
    assert CLIP_TOKEN_LIMIT == 77
