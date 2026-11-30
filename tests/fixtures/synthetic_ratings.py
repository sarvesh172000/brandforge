"""A synthetic calibration world: rating set, scored tables and human ratings.

Built around one latent "quality" per image that drives both the evaluator
signals and what the raters say, so a fit on it is expected to recover positive
weights and a positive heldout correlation. That is the point: a fixture of pure
noise would let a broken fitter pass, because every number would be
indistinguishable from zero either way.

Nothing here touches a model. The scored tables have exactly the columns
`brandforge.eval.run.score_set` produces, because that is what T08 reads.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from brandforge.human.rating_app import RATING_COLUMNS
from brandforge.human.rating_set import RatingItem, assign_splits, plan_brand, write_set

#: How on-brand an image of each kind tends to be, on a 0-1 latent scale.
SOURCE_QUALITY = {"base": 0.40, "lora": 0.80, "cross": 0.15}
BASE_CLIPSCORE = 25.0
RATERS = ("r1", "r2", "r3")


def _quality(source: str, rng: np.random.Generator) -> float:
    return float(np.clip(rng.normal(SOURCE_QUALITY[source], 0.14), 0.01, 0.99))


def _signal_row(item: RatingItem, quality: float, rng: np.random.Generator) -> dict:
    """One scored row: signals that track `quality`, plus the occasional gate failure."""
    text_ok = bool(rng.random() > 0.04)
    safe_ok = bool(rng.random() > 0.02)
    return {
        "image": Path(item.image_path).name,
        "prompt_id": item.prompt_id,
        "brand": item.adapter_brand or item.board_brand,
        "split": "val",
        "mode": item.mode,
        "attempt": 1,
        "seed": item.seed,
        "gpu_s": float(rng.uniform(2.0, 4.0)),
        "palette": float(np.clip(0.45 + 0.45 * quality + rng.normal(0, 0.06), 0, 1)),
        "palette_other": float(np.clip(0.40 - 0.10 * quality + rng.normal(0, 0.05), 0, 1)),
        "clipscore": float(BASE_CLIPSCORE + 4.0 * (quality - SOURCE_QUALITY["base"]) + rng.normal(0, 0.8)),
        "style": float(np.clip(0.20 + 0.60 * quality + rng.normal(0, 0.05), 0, 1)),
        "style_other": float(np.clip(0.30 - 0.10 * quality + rng.normal(0, 0.05), 0, 1)),
        "style_nearest_brand": item.board_brand,
        "style_is_leak": item.source == "cross",
        "text_ok": text_ok,
        "text_n_flagged": 0 if text_ok else 1,
        "text_max_conf": 0.0 if text_ok else 0.9,
        "text_max_area": 0.0 if text_ok else 0.02,
        "safe_ok": safe_ok,
        "p_nsfw": 0.01 if safe_ok else 0.8,
        "clipscore_norm": np.nan,
        "composite": np.nan,
        "above_threshold": None,
        "passed": None,
        "fail_reasons": None,
    }


def _rating_rows(item: RatingItem, quality: float, rng: np.random.Generator) -> list[dict]:
    """Three raters scoring the same image, each with their own noise and bias."""
    rows = []
    for index, rater in enumerate(RATERS):
        bias = (index - 1) * 0.15                       # one lenient, one strict rater
        score = int(np.clip(round(1 + 4 * quality + bias + rng.normal(0, 0.45)), 1, 5))
        rows.append(
            {
                "rater_id": rater,
                "item_id": item.item_id,
                "score": score,
                "publishable": int(score >= 4),
                "note": "",
                "app_mode": "rating",
                "order_index": 0,
                "seconds": 4.0,
                "rated_at": "2026-11-20T09:30:00+00:00",
            }
        )
    return rows


def build_rating_plan(
    gen_dir: Path,
    *,
    brands: tuple[str, str] = ("a", "b"),
    n_val: int = 40,
    counts: dict[str, int] | None = None,
    seed: int = 0,
) -> list[RatingItem]:
    """The real allocation from T07, over synthetic prompt ids."""
    items: list[RatingItem] = []
    for board, other in ((brands[0], brands[1]), (brands[1], brands[0])):
        prompt_ids = [f"val_{board}_{i:04d}" for i in range(n_val)]
        seeds = {p: 1000 + i for i, p in enumerate(prompt_ids)}
        items += plan_brand(prompt_ids, board, other, counts=counts, seed=seed,
                            gen_dir=gen_dir, seeds=seeds)
    return assign_splits(items, seed=seed)


def build_calibration_world(
    root: Path,
    *,
    brands: tuple[str, str] = ("a", "b"),
    n_val: int = 40,
    counts: dict[str, int] | None = None,
    n_test: int = 60,
    seed: int = 0,
    lora_lift: float = 0.35,
    clip_cost: float = 0.0,
) -> dict:
    """Write rating_set.csv, runs/scores_*.parquet and ratings.csv under `root`.

    Returns the paths plus the plan, so a test can reach for one item.
    """
    rng = np.random.default_rng(seed)
    runs_dir = root / "runs"
    gen_dir = runs_dir / "gen"
    items = build_rating_plan(gen_dir, brands=brands, n_val=n_val, counts=counts, seed=seed)

    by_set: dict[str, list[dict]] = {}
    ratings: list[dict] = []
    for item in items:
        quality = _quality(item.source, rng)
        by_set.setdefault(Path(item.image_path).parent.name, []).append(
            _signal_row(item, quality, rng)
        )
        ratings += _rating_rows(item, quality, rng)

    runs_dir.mkdir(parents=True, exist_ok=True)
    for set_name, rows in by_set.items():
        pd.DataFrame(rows).to_parquet(runs_dir / f"scores_{set_name}.parquet", index=False)

    rating_set_path = write_set(items, root / "human" / "rating_set.csv")
    ratings_path = root / "human" / "ratings.csv"
    pd.DataFrame(ratings)[list(RATING_COLUMNS)].to_csv(ratings_path, index=False)

    test_sets = build_test_sets(runs_dir, brands=brands, n_test=n_test, seed=seed,
                               lora_lift=lora_lift, clip_cost=clip_cost)
    return {
        "root": root,
        "runs_dir": runs_dir,
        "gen_dir": gen_dir,
        "rating_set": rating_set_path,
        "ratings": ratings_path,
        "items": items,
        "test_sets": test_sets,
    }


def build_test_sets(
    runs_dir: Path,
    *,
    brands: tuple[str, str] = ("a", "b"),
    n_test: int = 60,
    seed: int = 0,
    lora_lift: float = 0.35,
    clip_cost: float = 0.0,
) -> dict[str, Path]:
    """Matched G0/G1 tables: same prompts, same seeds, LoRA shifted up by `lora_lift`.

    `clip_cost` subtracts from the LoRA rows' CLIPScore, for the realistic
    tension the headline claim is about: the adapter buys brand fit and pays a
    little prompt alignment.
    """
    rng = np.random.default_rng(seed + 1)
    written: dict[str, Path] = {}
    for brand in brands:
        prompt_ids = [f"test_{brand}_{i:04d}" for i in range(n_test)]
        seeds = {p: 5000 + i for i, p in enumerate(prompt_ids)}
        for mode, lift in (("base", 0.0), ("lora", lora_lift)):
            rows = []
            for prompt_id in prompt_ids:
                quality = float(np.clip(rng.normal(SOURCE_QUALITY["base"] + lift, 0.14), 0.01, 0.99))
                item = RatingItem(
                    item_id=f"{brand}_{mode}_{prompt_id}",
                    board_brand=brand,
                    source=mode,
                    adapter_brand="" if mode == "base" else brand,
                    mode=mode,
                    prompt_id=prompt_id,
                    seed=seeds[prompt_id],
                    image_path=str(runs_dir / "gen" / f"test_{brand}_{mode}" / f"{prompt_id}.png"),
                    split="heldout",
                )
                row = _signal_row(item, quality, rng)
                row["split"] = "test"
                if mode == "lora":
                    row["clipscore"] -= clip_cost
                rows.append(row)
            path = runs_dir / f"scores_test_{brand}_{mode}.parquet"
            pd.DataFrame(rows).to_parquet(path, index=False)
            written[f"test_{brand}_{mode}"] = path
    return written
