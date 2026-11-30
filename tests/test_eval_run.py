"""T05: the sidecar contract and end-to-end scoring of a generated set."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from brandforge.common.sidecar import Sidecar, read_set
from brandforge.eval.align import ClipScorer
from brandforge.eval.composite import EvaluatorParams
from brandforge.eval.run import aggregate, discover_sets, main, run, score_set
from brandforge.eval.safety import NsfwGate
from brandforge.eval.style import EmbeddingCache, SiglipEmbedder
from brandforge.eval.text import OcrGate
from tests.fixtures.stub_backends import (
    StubClassifier,
    StubClipScorer,
    StubEmbedder,
    StubReader,
    box,
)
from tests.fixtures.synthetic_kit import build_config, build_kit, photo_like

PARAMS = EvaluatorParams(
    weights=[1.0, 1.0, 1.0],
    threshold=-10.0,  # permissive, so gate behaviour is what the tests isolate
    feature_mean=[0.5, 0.5, 1.0],
    feature_std=[0.2, 0.2, 0.2],
    clipscore_base_median=25.0,
)


def make_sidecar(**overrides) -> Sidecar:
    kwargs = {
        "image": "img_000.png",
        "prompt_id": "test_a_0000",
        "brand": "a",
        "split": "test",
        "mode": "lora",
        "prompt": "running shoe, wet asphalt, low angle",
        "prompt_sent": "syn style, running shoe, wet asphalt, low angle",
        "negative_prompt": "text, watermark",
        "seed": 12345,
        "steps": 30,
        "cfg": 6.0,
        "gpu_s": 4.2,
    }
    kwargs.update(overrides)
    return Sidecar(**kwargs)


def build_generated_set(tmp_path, n=3, brand="a", mode="lora"):
    """A kit plus a directory of generated images and their sidecars."""
    build_kit(tmp_path, brand, n_images=2, side=128, trigger="syn style")
    set_dir = tmp_path / "runs" / "gen" / f"test_{brand}_{mode}"
    set_dir.mkdir(parents=True)
    for i in range(n):
        name = f"img_{i:03d}.png"
        photo_like(100 + i, 128).save(set_dir / name)
        make_sidecar(
            image=name, prompt_id=f"test_{brand}_{i:04d}", brand=brand, mode=mode,
            prompt=f"subject {i}, a place, side profile, hard light", seed=1000 + i,
        ).write(set_dir)
    return set_dir


def backends(tmp_path, *, detections=None, p_nsfw=0.01, clip=24.0):
    return {
        "embedder": SiglipEmbedder(
            encode_fn=StubEmbedder(), cache=EmbeddingCache(tmp_path / "cache", "test/model")
        ),
        "scorer": ClipScorer(score_fn=StubClipScorer(score=clip)),
        "ocr": OcrGate(reader=StubReader(detections or [])),
        "nsfw": NsfwGate(classifier=StubClassifier(p_nsfw=p_nsfw)),
    }


# --------------------------------------------------------------------------- #
# the sidecar contract
# --------------------------------------------------------------------------- #
def test_sidecar_round_trips(tmp_path):
    car = make_sidecar()
    path = car.write(tmp_path)
    assert path.name == "img_000.json"
    assert Sidecar.read(path) == car


def test_sidecar_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="unknown mode"):
        make_sidecar(mode="magic")


def test_sidecar_rejects_a_truncated_file(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(json.dumps({"image": "x.png", "brand": "a"}))
    with pytest.raises(ValueError, match="missing sidecar fields"):
        Sidecar.read(path)


def test_sidecar_defaults_attempt_to_one(tmp_path):
    raw = json.loads(json.dumps(make_sidecar().__dict__))
    raw.pop("attempt")
    raw.pop("adapter_weights")
    path = tmp_path / "x.json"
    path.write_text(json.dumps(raw))
    assert Sidecar.read(path).attempt == 1


def test_read_set_is_ordered_and_complete(tmp_path):
    set_dir = build_generated_set(tmp_path, n=4)
    cars = read_set(set_dir)
    assert [c.prompt_id for c in cars] == [f"test_a_{i:04d}" for i in range(4)]


def test_read_set_refuses_an_empty_directory(tmp_path):
    empty = tmp_path / "nothing"
    empty.mkdir()
    with pytest.raises(ValueError, match="no sidecars"):
        read_set(empty)


def test_read_set_refuses_a_missing_directory(tmp_path):
    with pytest.raises(ValueError, match="no generated set"):
        read_set(tmp_path / "absent")


# --------------------------------------------------------------------------- #
# scoring a set
# --------------------------------------------------------------------------- #
def test_every_signal_lands_in_the_table(tmp_path):
    set_dir = build_generated_set(tmp_path, n=3)
    df = score_set(set_dir, brands_dir=tmp_path / "brands", params=PARAMS, **backends(tmp_path))
    assert len(df) == 3
    for column in ("palette", "style", "style_other", "clipscore", "text_ok", "safe_ok",
                   "p_nsfw", "composite", "passed", "gpu_s"):
        assert column in df.columns, column
    assert df["palette"].between(0, 1).all()
    assert df["gpu_s"].eq(4.2).all()


def test_clipscore_is_scored_against_the_trigger_free_prompt(tmp_path):
    set_dir = build_generated_set(tmp_path, n=2)
    stub = StubClipScorer()
    kwargs = backends(tmp_path)
    kwargs["scorer"] = ClipScorer(score_fn=stub)
    score_set(set_dir, brands_dir=tmp_path / "brands", params=PARAMS, **kwargs)
    assert stub.seen, "the scorer should have been called"
    assert not any("syn style" in p for p in stub.seen)


def test_text_failure_blocks_the_pass(tmp_path):
    set_dir = build_generated_set(tmp_path, n=2)
    dets = [(box(0, 0, 60, 60), "SALE", 0.95)]  # 22% of a 128px frame
    df = score_set(
        set_dir, brands_dir=tmp_path / "brands", params=PARAMS,
        **backends(tmp_path, detections=dets),
    )
    assert not df["text_ok"].any()
    assert not df["passed"].any()
    assert df["fail_reasons"].str.contains("text").all()


def test_nsfw_failure_blocks_the_pass(tmp_path):
    set_dir = build_generated_set(tmp_path, n=2)
    df = score_set(
        set_dir, brands_dir=tmp_path / "brands", params=PARAMS,
        **backends(tmp_path, p_nsfw=0.99),
    )
    assert not df["safe_ok"].any()
    assert not df["passed"].any()
    assert df["fail_reasons"].str.contains("safety").all()


def test_without_params_signals_are_scored_but_no_verdict_is_given(tmp_path):
    """Hard rule 4: no pass/fail before calibration freezes the threshold."""
    set_dir = build_generated_set(tmp_path, n=2)
    df = score_set(set_dir, brands_dir=tmp_path / "brands", params=None, **backends(tmp_path))
    assert df["palette"].notna().all()
    assert df["style"].notna().all()
    assert df["composite"].isna().all()
    assert df["passed"].isna().all()


def test_clipscore_norm_needs_the_base_median(tmp_path):
    set_dir = build_generated_set(tmp_path, n=2)
    no_median = EvaluatorParams(**{**PARAMS.__dict__, "clipscore_base_median": None})
    df = score_set(set_dir, brands_dir=tmp_path / "brands", params=no_median, **backends(tmp_path))
    assert df["clipscore_norm"].isna().all()
    assert df["passed"].isna().all()


def test_clipscore_norm_divides_by_the_base_median(tmp_path):
    set_dir = build_generated_set(tmp_path, n=2)
    df = score_set(
        set_dir, brands_dir=tmp_path / "brands", params=PARAMS,
        **backends(tmp_path, clip=50.0),
    )
    assert df["clipscore_norm"].eq(2.0).all()  # 50 / 25


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def test_aggregate_reports_the_signal_means(tmp_path):
    set_dir = build_generated_set(tmp_path, n=3)
    df = score_set(set_dir, brands_dir=tmp_path / "brands", params=PARAMS, **backends(tmp_path))
    metrics = aggregate(df)
    assert metrics["n_images"] == 3
    assert metrics["brands"] == ["a"]
    assert metrics["modes"] == ["lora"]
    assert metrics["calibrated"] is True
    assert metrics["palette_mean"] == pytest.approx(df["palette"].mean())
    assert metrics["gpu_s_total"] == pytest.approx(3 * 4.2)


def test_aggregate_marks_an_uncalibrated_set(tmp_path):
    set_dir = build_generated_set(tmp_path, n=2)
    df = score_set(set_dir, brands_dir=tmp_path / "brands", params=None, **backends(tmp_path))
    metrics = aggregate(df)
    assert metrics["calibrated"] is False
    assert "pass_rate" not in metrics


def test_aggregate_counts_gate_failures(tmp_path):
    set_dir = build_generated_set(tmp_path, n=2)
    df = score_set(
        set_dir, brands_dir=tmp_path / "brands", params=PARAMS,
        **backends(tmp_path, detections=[(box(0, 0, 60, 60), "X", 0.9)], p_nsfw=0.99),
    )
    metrics = aggregate(df)
    assert metrics["text_fail_rate"] == 1.0
    assert metrics["nsfw_fail_rate"] == 1.0


# --------------------------------------------------------------------------- #
# the CLI writes two files, only one of which is a result
# --------------------------------------------------------------------------- #
def test_run_writes_parquet_and_a_result(tmp_path, monkeypatch, capsys):
    set_dir = build_generated_set(tmp_path, n=3)
    build_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    table_path, result_path = run(
        set_dir.name, gen_dir=tmp_path / "runs" / "gen", brands_dir=tmp_path / "brands",
        config_path=tmp_path / "configs" / "default.yaml", runs_dir=tmp_path / "runs",
        **backends(tmp_path),
    )
    assert table_path.suffix == ".parquet"
    restored = pd.read_parquet(table_path)
    assert len(restored) == 3

    payload = json.loads(result_path.read_text())
    assert payload["name"] == f"scores_{set_dir.name}"
    assert payload["metrics"]["n_images"] == 3
    assert "manifest" in payload
    # The per-image table is intermediate; it must not be in results/.
    assert not (tmp_path / "results" / f"scores_{set_dir.name}.parquet").exists()
    assert "does not exist yet" in capsys.readouterr().out


def test_discover_sets_finds_directories_with_sidecars(tmp_path):
    build_generated_set(tmp_path, n=2, mode="lora")
    build_generated_set(tmp_path, n=2, mode="base")
    (tmp_path / "runs" / "gen" / "empty").mkdir()
    assert discover_sets(tmp_path / "runs" / "gen") == ["test_a_base", "test_a_lora"]


def test_cli_requires_a_target(tmp_path):
    with pytest.raises(SystemExit):
        main([])


def test_cli_reports_when_there_is_nothing_to_score(tmp_path, capsys):
    assert main(["--all", "--gen-dir", str(tmp_path / "nothing")]) == 1
    assert "no generated sets" in capsys.readouterr().err
