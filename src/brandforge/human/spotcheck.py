"""The blind spot-check of delivered images (T11, docs/04 §2, §3).

This is the number that answers the obvious objection. The loop retries until
the evaluator says pass, so the loop's own pass rate is near 100% by
construction and proves nothing (docs/04 §3). Two things make it mean
something: agreement with held-out human ratings (T08), and this -- the share
of images people would actually publish, judged by people who were not told
which system made them or that anything had passed anything.

50 accepted test images, 25 per brand, each rated publishable yes/no by at
least two raters; the headline is the majority rate with a Wilson interval,
because 50 is small enough that a normal interval misbehaves near the ends.

The set is drawn from the loop's `accepted/` directory, so the images rated are
exactly the images the system delivered -- not a re-render, and not the best
attempt of a request that was never accepted.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from brandforge.common.manifest import write_result
from brandforge.common.sidecar import Sidecar, read_set
from brandforge.common.stats import krippendorff_alpha, wilson_ci
from brandforge.data.kit import CONFIG_PATH, load_config
from brandforge.eval.calibrate import load_human_labels, rater_matrix
from brandforge.human.rating_app import SPOTCHECK_RATINGS_PATH
from brandforge.human.rating_set import (
    SPOTCHECK_PER_BRAND,
    SPOTCHECK_SET_PATH,
    RatingItem,
    build_spotcheck_set,
    write_set,
)
from brandforge.human.rating_set import (
    read_set as read_rating_set,
)
from brandforge.loop.regenerate import ACCEPTED_DIR, LOOP_DIR

RESULTS_DIR = Path("results")
#: docs/02 §3.6: "rated publishable yes/no by at least 2 raters".
MIN_RATERS = 2


def accepted_sidecars(brand: str, loop_dir: Path = LOOP_DIR) -> list[Sidecar]:
    """Every image the loop delivered for one brand."""
    directory = Path(loop_dir) / f"test_{brand}" / ACCEPTED_DIR
    if not directory.is_dir():
        raise ValueError(
            f"no accepted images at {directory}. Run `make loop` first (T09); it gathers "
            "what it delivered there."
        )
    cars = read_set(directory)
    off_split = sorted({c.split for c in cars} - {"test"})
    if off_split:
        raise ValueError(
            f"{directory} holds {off_split} images; the spot-check reports on delivered "
            "**test** images (docs/02 §3.6)"
        )
    return cars


def build_set(
    brands: list[str],
    *,
    loop_dir: Path = LOOP_DIR,
    out_path: Path = SPOTCHECK_SET_PATH,
    per_brand: int = SPOTCHECK_PER_BRAND,
    seed: int = 0,
) -> list[RatingItem]:
    """Sample `per_brand` delivered images per brand and write the set CSV."""
    if not brands:
        raise ValueError("no brands configured")
    items: list[RatingItem] = []
    for brand in brands:
        directory = Path(loop_dir) / f"test_{brand}" / ACCEPTED_DIR
        items += build_spotcheck_set(
            accepted_sidecars(brand, loop_dir), directory, per_brand=per_brand, seed=seed
        )
    missing = [i for i in items if not Path(i.image_path).exists()]
    if missing:
        raise ValueError(
            f"{len(missing)} sampled images do not exist (first: {missing[0].image_path}); "
            "the accepted directory and its sidecars disagree"
        )
    write_set(items, out_path)
    return items


# --------------------------------------------------------------------------- #
# the rate


def rater_agreement(ratings_path: Path, item_ids: list[str]) -> dict:
    """How much the raters agreed on publishable: alpha plus raw agreement.

    Binary labels, so Krippendorff is nominal and the pairwise number is plain
    percent agreement -- a rank correlation on two values would be noise.
    """
    import pandas as pd

    votes = rater_matrix(ratings_path, item_ids, "publishable")
    raters = sorted(pd.read_csv(ratings_path)["rater_id"].unique().tolist())

    pairwise = {}
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            both = np.isfinite(votes[i]) & np.isfinite(votes[j])
            if not both.any():
                continue
            pairwise[f"{raters[i]}~{raters[j]}"] = float((votes[i][both] == votes[j][both]).mean())

    return {
        "n_raters": len(raters),
        "raters": raters,
        "krippendorff_alpha_publishable": krippendorff_alpha(votes, "nominal"),
        "pairwise_agreement": pairwise,
        "mean_pairwise_agreement": (
            float(np.mean(list(pairwise.values()))) if pairwise else None
        ),
    }


def spotcheck_metrics(
    items: list[RatingItem],
    ratings_path: Path = SPOTCHECK_RATINGS_PATH,
    *,
    min_raters: int = MIN_RATERS,
) -> dict:
    """Majority-publishable rate over the rated items, with a Wilson interval."""
    if not items:
        raise ValueError("the spot-check set is empty")

    labels = load_human_labels(ratings_path, min_raters=min_raters).set_index("item_id")
    by_item = {i.item_id: i for i in items}
    rated = [i for i in items if i.item_id in labels.index]
    if not rated:
        raise ValueError(
            f"none of the {len(items)} spot-check images has {min_raters} ratings yet. "
            "Run `make spotcheck-app` for each rater (docs/02 §3.6)."
        )

    verdicts = {i.item_id: int(labels.loc[i.item_id, "publishable_majority"]) for i in rated}
    yes = sum(verdicts.values())
    metrics: dict = {
        "n_set": len(items),
        "n_rated": len(rated),
        "n_unrated": len(items) - len(rated),
        "min_raters": min_raters,
        "publishable": wilson_ci(yes, len(rated)),
        "unanimous_yes": float(
            np.mean([
                labels.loc[i, "publishable_votes"] == labels.loc[i, "n_raters"] for i in verdicts
            ])
        ),
        # Delivered images people would not publish: the write-up looks these up
        # in the loop's attempt log to say what the evaluator missed.
        "rejected_prompt_ids": sorted(
            by_item[item_id].prompt_id for item_id, ok in verdicts.items() if not ok
        ),
    }
    for brand in sorted({i.board_brand for i in rated}):
        ids = [i.item_id for i in rated if i.board_brand == brand]
        metrics[f"publishable_{brand}"] = wilson_ci(sum(verdicts[i] for i in ids), len(ids))

    metrics.update(rater_agreement(ratings_path, [i.item_id for i in rated]))
    return metrics


# --------------------------------------------------------------------------- #
# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blind spot-check of delivered images (T11).")
    parser.add_argument("--build", action="store_true", help="sample the set and write the CSV")
    parser.add_argument("--report", action="store_true", help="write results/spotcheck.json")
    parser.add_argument("--set", dest="set_path", type=Path, default=SPOTCHECK_SET_PATH)
    parser.add_argument("--ratings", type=Path, default=SPOTCHECK_RATINGS_PATH)
    parser.add_argument("--loop-dir", type=Path, default=LOOP_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--per-brand", type=int, default=SPOTCHECK_PER_BRAND)
    parser.add_argument("--min-raters", type=int, default=MIN_RATERS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if not (args.build or args.report):
        parser.error("pass --build, --report, or both")

    try:
        config = load_config(args.config)
        brands = list(config.get("brands") or [])

        if args.build:
            items = build_set(
                brands, loop_dir=args.loop_dir, out_path=args.set_path,
                per_brand=args.per_brand, seed=args.seed,
            )
            print(f"wrote {args.set_path} ({len(items)} images)")
            print("now run `make spotcheck-app` for each rater: ?rater=r1, r2, ...")

        if args.report:
            metrics = spotcheck_metrics(
                read_rating_set(args.set_path), args.ratings, min_raters=args.min_raters
            )
            path = write_result("spotcheck", metrics, config, args.results_dir)
            print(f"wrote {path}")
            point = metrics["publishable"]
            print(
                f"  publishable {point['point']:.1%} "
                f"(95% CI {point['low']:.1%}-{point['high']:.1%}, n={point['n']})"
            )
            if metrics["n_unrated"]:
                print(f"  note: {metrics['n_unrated']} image(s) still need a {args.min_raters}nd rater")
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
