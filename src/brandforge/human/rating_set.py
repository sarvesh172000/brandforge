"""The 120-image human rating set, and the spot-check set (docs/02 §3.6).

Per brand: 20 base, 30 LoRA and 10 *other*-brand LoRA images, drawn from **val**
prompts so the 200 test prompts per brand stay untouched (hard rule 4). Split
60 calib / 60 heldout, stratified by brand and source, because the calib half
fits the evaluator's weights and threshold and the heldout half is the only
place agreement may be reported.

The plan is a pure function of the committed prompt files and one seed, and it
is computed *before* anything is generated, so the GPU renders exactly the 120
images the raters will see and not 240 of which half are discarded.

Allocation. 60 slots over `n_val` = 40 prompts means 20 prompts must appear
twice; the allocation below guarantees no prompt appears twice *in the same
source* and none appears three times, so every rated item is a distinct image.

The cross items use the board brand's own prompt with the other brand's
adapter: same requested content, wrong house style, which is what makes them
hard negatives for calibration rather than merely different pictures. Leakage
itself (B8) is measured by the evaluator on the test sets, not here.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from brandforge.common.sidecar import Sidecar
from brandforge.data.kit import BRANDS_DIR, load_config, load_kit
from brandforge.data.prompts import OUT_DIR as PROMPTS_DIR
from brandforge.data.prompts import read_jsonl
from brandforge.gen.pipeline import GEN_DIR, SdxlGenerator, image_name, write_results

HUMAN_DIR = Path("human")
RATING_SET_PATH = HUMAN_DIR / "rating_set.csv"
SPOTCHECK_SET_PATH = HUMAN_DIR / "spotcheck_set.csv"

SOURCES = ("base", "lora", "cross")
PER_BRAND_SOURCES = {"base": 20, "lora": 30, "cross": 10}   # docs/02 §3.6
SPLITS = ("calib", "heldout")
SPOTCHECK_PER_BRAND = 25

#: Columns a rater must never be shown; `rating_app` asserts its view omits them.
HIDDEN_COLUMNS = ("source", "adapter_brand", "mode", "split")


@dataclass(frozen=True)
class RatingItem:
    """One image to be rated, and everything needed to find and audit it."""

    item_id: str          # stable across reruns: <board_brand>_<source>_<prompt_id>
    board_brand: str      # whose board the rater judges it against
    source: str           # base | lora | cross  (hidden from the rater)
    adapter_brand: str    # which brand's LoRA produced it; "" for base
    mode: str             # the generation mode: base | lora
    prompt_id: str
    seed: int
    image_path: str       # repo-relative
    split: str = ""       # calib | heldout  (hidden from the rater)

    @property
    def set_dir(self) -> Path:
        return Path(self.image_path).parent


COLUMNS = tuple(f.name for f in fields(RatingItem))


def set_dir_name(board_brand: str, source: str, adapter_brand: str) -> str:
    """Directory under `runs/gen/` for one (brand, source) group.

    Cross images get their own directory rather than sharing the other brand's,
    because they are that brand's adapter over *this* brand's prompts and would
    otherwise be mistaken for a plain val set.
    """
    if source == "cross":
        return f"val_{board_brand}_cross_{adapter_brand}"
    return f"val_{board_brand}_{source}"


def _source_plan(source: str, board_brand: str, other_brand: str) -> tuple[str, str]:
    """(mode, adapter_brand) for a source."""
    if source == "base":
        return "base", ""
    if source == "lora":
        return "lora", board_brand
    if source == "cross":
        return "lora", other_brand
    raise ValueError(f"unknown rating source {source!r}; expected one of {SOURCES}")


def _check_counts(counts: dict[str, int], n_val: int, brand: str) -> None:
    total = sum(counts.values())
    largest = max(counts.values())
    if largest > n_val:
        raise ValueError(
            f"brand {brand}: source needs {largest} images but only {n_val} val prompts exist; "
            "one source cannot reuse a prompt. Raise prompts.n_val in configs/default.yaml."
        )
    if total > n_val + largest:
        raise ValueError(
            f"brand {brand}: {total} rating images over {n_val} val prompts cannot avoid using a "
            f"prompt three times (largest source is {largest}). Raise prompts.n_val."
        )


def plan_brand(
    prompt_ids: list[str],
    board_brand: str,
    other_brand: str,
    *,
    counts: dict[str, int] | None = None,
    seed: int = 0,
    gen_dir: Path = GEN_DIR,
    seeds: dict[str, int] | None = None,
) -> list[RatingItem]:
    """The items for one brand's panel, deterministic in `seed` and the prompt ids."""
    counts = dict(counts or PER_BRAND_SOURCES)
    n_val = len(prompt_ids)
    _check_counts(counts, n_val, board_brand)

    rng = np.random.default_rng([seed, int.from_bytes(board_brand.encode(), "big")])
    order = [prompt_ids[i] for i in rng.permutation(n_val)]

    # Largest source first, so the doubled tail never lands on its own block.
    ordered_sources = sorted(counts, key=lambda s: (-counts[s], s))
    slots = [s for s in ordered_sources for _ in range(counts[s])]
    pool = order + order[: len(slots) - n_val]

    items = []
    for prompt_id, source in zip(pool, slots):
        mode, adapter = _source_plan(source, board_brand, other_brand)
        directory = Path(gen_dir) / set_dir_name(board_brand, source, adapter)
        items.append(
            RatingItem(
                item_id=f"{board_brand}_{source}_{prompt_id}",
                board_brand=board_brand,
                source=source,
                adapter_brand=adapter,
                mode=mode,
                prompt_id=prompt_id,
                seed=int((seeds or {}).get(prompt_id, -1)),
                image_path=str(directory / image_name(prompt_id)),
            )
        )
    return items


def assign_splits(items: list[RatingItem], *, seed: int = 0) -> list[RatingItem]:
    """Half of every (brand, source) group to calib, half to heldout.

    Stratifying matters: if calib drew more cross images than heldout, the
    threshold would be fitted against an easier negative class than the one
    agreement is reported on.

    An odd group cannot split in half, so each group starts on whichever side is
    currently behind. That keeps the two halves equal overall instead of letting
    every remainder pile up on calib -- which is what would happen with a fixed
    start, and would quietly shrink the heldout set agreement is reported on.
    """
    out: list[RatingItem] = []
    groups: dict[tuple[str, str], list[RatingItem]] = {}
    for item in items:
        groups.setdefault((item.board_brand, item.source), []).append(item)

    imbalance = 0          # calib minus heldout, so far
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda i: i.item_id)
        rng = np.random.default_rng([seed, *(int.from_bytes(p.encode(), "big") for p in key)])
        start = 0 if imbalance <= 0 else 1
        for position, index in enumerate(rng.permutation(len(group))):
            split = SPLITS[(position + start) % 2]
            imbalance += 1 if split == "calib" else -1
            out.append(RatingItem(**{**asdict(group[index]), "split": split}))
    return sorted(out, key=lambda i: i.item_id)


def build_plan(
    brands: list[str],
    *,
    prompts_dir: Path = PROMPTS_DIR,
    gen_dir: Path = GEN_DIR,
    counts: dict[str, int] | None = None,
    seed: int = 0,
) -> list[RatingItem]:
    """The whole rating set plan: every brand's panel, split into calib/heldout."""
    if len(brands) != 2:
        raise ValueError(
            f"the rating set needs exactly 2 brands to build cross-brand items, got {brands}"
        )
    items: list[RatingItem] = []
    for board_brand, other_brand in ((brands[0], brands[1]), (brands[1], brands[0])):
        records = read_jsonl(Path(prompts_dir) / f"val_{board_brand}.jsonl")
        if not records:
            raise ValueError(f"no val prompts for brand {board_brand}; run `make prompts` first")
        off_split = sorted({r.get("split") for r in records} - {"val"})
        if off_split:
            raise ValueError(
                f"val_{board_brand}.jsonl contains {off_split} prompts. The rating set is built from "
                "val prompts only -- test prompts are never used for tuning (hard rule 4)."
            )
        seeds = {r["id"]: int(r["seeds"][0]) for r in records}
        items += plan_brand(
            [r["id"] for r in records], board_brand, other_brand,
            counts=counts, seed=seed, gen_dir=gen_dir, seeds=seeds,
        )
    return assign_splits(items, seed=seed)


def plan_summary(items: list[RatingItem]) -> dict[str, int]:
    """Counts the done-check reads: total, per source, per split, per brand."""
    summary = {"total": len(items)}
    for item in items:
        for key in (
            f"brand_{item.board_brand}",
            f"source_{item.source}",
            f"split_{item.split or 'unassigned'}",
            f"brand_{item.board_brand}_{item.split or 'unassigned'}",
        ):
            summary[key] = summary.get(key, 0) + 1
    return summary


def verify_plan(items: list[RatingItem], *, counts: dict[str, int] | None = None) -> None:
    """Refuse a plan that would quietly break a downstream guarantee."""
    counts = dict(counts or PER_BRAND_SOURCES)
    ids = [i.item_id for i in items]
    if len(set(ids)) != len(ids):
        duplicate = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate rating items: {duplicate[:5]}")

    bad_split = sorted({i.split for i in items} - set(SPLITS))
    if bad_split:
        raise ValueError(f"items with no calib/heldout split: {bad_split}")

    not_val = sorted({i.prompt_id for i in items if not i.prompt_id.startswith("val_")})
    if not_val:
        raise ValueError(
            f"{len(not_val)} rating items use non-val prompts ({not_val[:3]}); test prompts are "
            "never used for threshold tuning (hard rule 4)"
        )

    paths = [i.image_path for i in items]
    if len(set(paths)) != len(paths):
        raise ValueError("two rating items point at the same image file")

    summary = plan_summary(items)
    for source, expected in counts.items():
        got = summary.get(f"source_{source}", 0)
        brands = {i.board_brand for i in items}
        if got != expected * len(brands):
            raise ValueError(
                f"source {source}: {got} items, expected {expected} per brand "
                f"over {len(brands)} brands"
            )
    for split in SPLITS:
        got = summary.get(f"split_{split}", 0)
        if got * 2 != len(items):
            raise ValueError(f"split {split} holds {got} of {len(items)} items; halves must match")


def missing_images(items: list[RatingItem], root: Path = Path()) -> list[RatingItem]:
    return [i for i in items if not (Path(root) / i.image_path).exists()]


def verify_against_sidecars(items: list[RatingItem], root: Path = Path()) -> list[str]:
    """Check each image was generated from the prompt and seed the plan claims.

    Catches the stale-set-directory failure: prompts rebuilt, images not, and a
    rater rating last week's picture under this week's id.
    """
    problems = []
    for item in items:
        path = Path(root) / item.image_path
        sidecar_path = path.with_suffix(".json")
        if not sidecar_path.exists():
            problems.append(f"{item.item_id}: no sidecar at {sidecar_path}")
            continue
        car = Sidecar.read(sidecar_path)
        if car.prompt_id != item.prompt_id:
            problems.append(f"{item.item_id}: sidecar prompt_id {car.prompt_id!r}")
        if item.seed >= 0 and car.seed != item.seed:
            problems.append(f"{item.item_id}: sidecar seed {car.seed}, plan says {item.seed}")
        if car.mode != item.mode:
            problems.append(f"{item.item_id}: sidecar mode {car.mode!r}, plan says {item.mode!r}")
        expected_brand = item.adapter_brand or item.board_brand
        if car.brand != expected_brand:
            problems.append(
                f"{item.item_id}: sidecar brand {car.brand!r}, plan expects {expected_brand!r}"
            )
    return problems


# --------------------------------------------------------------------------- #
# CSV


def write_set(items: list[RatingItem], path: Path = RATING_SET_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        for item in sorted(items, key=lambda i: i.item_id):
            writer.writerow(asdict(item))
    return path


def read_set(path: Path = RATING_SET_PATH) -> list[RatingItem]:
    path = Path(path)
    if not path.exists():
        raise ValueError(
            f"no rating set at {path}; build it with "
            "`python -m brandforge.human.rating_set --build` (T07)"
        )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has a header but no rows")
    unknown = sorted(set(rows[0]) - set(COLUMNS))
    absent = sorted(set(COLUMNS) - set(rows[0]))
    if unknown or absent:
        raise ValueError(
            f"{path} has the wrong columns: unexpected {unknown}, missing {absent}. "
            f"Expected exactly {list(COLUMNS)}."
        )
    return [
        RatingItem(**{**row, "seed": int(row["seed"])})  # type: ignore[arg-type]
        for row in rows
    ]


# --------------------------------------------------------------------------- #
# Generation of exactly the planned images (GPU)


def generate_plan_images(
    items: list[RatingItem],
    *,
    prompts_dir: Path = PROMPTS_DIR,
    generator: SdxlGenerator | None = None,
    config: dict | None = None,
    brands_dir: Path = BRANDS_DIR,
    overwrite: bool = False,
    root: Path = Path(),
) -> dict[str, int]:
    """Render the planned images, one group per set directory. Needs a GPU.

    Groups by directory so each mode and adapter combination is applied once,
    and skips images that already exist so an interrupted run resumes cheaply.
    """
    config = config if config is not None else {}
    groups: dict[Path, list[RatingItem]] = {}
    for item in items:
        groups.setdefault(Path(root) / item.set_dir, []).append(item)

    generator = generator or SdxlGenerator(config=config, brands_dir=brands_dir)
    adapters = sorted({i.adapter_brand for i in items if i.adapter_brand})
    if adapters:
        generator.load_adapters(adapters, with_lcm=False)

    written: dict[str, int] = {}
    for out_dir in sorted(groups):
        group = groups[out_dir]
        todo = group if overwrite else [i for i in group if not (Path(root) / i.image_path).exists()]
        written[out_dir.name] = 0
        if not todo:
            print(f"{out_dir}: all {len(group)} images already generated")
            continue
        wanted = {i.prompt_id for i in todo}
        prompt_brand = group[0].board_brand
        records = [
            r for r in read_jsonl(Path(prompts_dir) / f"val_{prompt_brand}.jsonl")
            if r["id"] in wanted
        ]
        # The adapter brand drives the kit and the trigger; base has neither.
        gen_brand = group[0].adapter_brand or prompt_brand
        if gen_brand != prompt_brand:
            # A cross image is the other brand's LoRA answering this brand's
            # request, so it must carry *that* LoRA's activation token. Left on
            # the board brand's trigger the adapter barely fires and the item
            # degenerates into a second base image instead of a hard negative.
            trigger = load_kit(gen_brand, brands_dir).trigger
            records = [{**r, "trigger": trigger} for r in records]
        results = generator.generate(records, brand=gen_brand, mode=group[0].mode)
        write_results(results, out_dir)
        written[out_dir.name] = len(results)
        print(f"{out_dir}: {len(results)} images ({group[0].mode}, adapter {gen_brand})")
    return written


# --------------------------------------------------------------------------- #
# Spot-check set (T09 feeds this)


def build_spotcheck_set(
    sidecars: list[Sidecar],
    accepted_dir: Path,
    *,
    per_brand: int = SPOTCHECK_PER_BRAND,
    seed: int = 0,
) -> list[RatingItem]:
    """`per_brand` loop-**accepted** test images per brand, publishable yes/no only.

    Takes sidecars rather than a directory layout so T09 owns where accepted
    images live; any directory the loop writes with sidecars works here.
    """
    by_brand: dict[str, list[Sidecar]] = {}
    for car in sidecars:
        by_brand.setdefault(car.brand, []).append(car)

    items: list[RatingItem] = []
    for brand in sorted(by_brand):
        cars = sorted(by_brand[brand], key=lambda c: (c.prompt_id, c.attempt))
        if len(cars) < per_brand:
            raise ValueError(
                f"brand {brand}: only {len(cars)} accepted images, need {per_brand} for the "
                "spot-check (docs/02 §3.6). Run `make loop` over all test prompts first."
            )
        rng = np.random.default_rng([seed, int.from_bytes(brand.encode(), "big")])
        for index in sorted(rng.permutation(len(cars))[:per_brand]):
            car = cars[index]
            items.append(
                RatingItem(
                    item_id=f"{brand}_accepted_{Path(car.image).stem}",
                    board_brand=brand,
                    source="accepted",
                    adapter_brand=brand,
                    mode=car.mode,
                    prompt_id=car.prompt_id,
                    seed=car.seed,
                    image_path=str(Path(accepted_dir) / car.image),
                    split="spotcheck",
                )
            )
    return items


# --------------------------------------------------------------------------- #
# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan, render and write the human rating set (T07).")
    parser.add_argument("--build", action="store_true", help="write human/rating_set.csv")
    parser.add_argument("--generate", action="store_true", help="(GPU) render the planned images")
    parser.add_argument("--allow-missing-images", action="store_true",
                        help="write the CSV before the images exist (plan review only)")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    parser.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    parser.add_argument("--out", type=Path, default=RATING_SET_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        brands = list(config.get("brands") or [])
        items = build_plan(brands, prompts_dir=args.prompts_dir, gen_dir=args.gen_dir, seed=args.seed)
        verify_plan(items)
        summary = plan_summary(items)
        print(" ".join(f"{k}={v}" for k, v in sorted(summary.items())))

        if args.generate:
            generate_plan_images(items, prompts_dir=args.prompts_dir, config=config,
                                 brands_dir=args.brands_dir)

        absent = missing_images(items)
        if absent and not args.allow_missing_images:
            raise ValueError(
                f"{len(absent)} of {len(items)} planned images do not exist yet (first: "
                f"{absent[0].image_path}). Render them with `--generate` on the GPU box, or pass "
                "--allow-missing-images to review the plan alone."
            )
        if not absent:
            problems = verify_against_sidecars(items)
            if problems:
                raise ValueError(
                    f"{len(problems)} rating items disagree with their sidecars; "
                    f"first: {problems[0]}"
                )

        if args.build:
            print(f"wrote {write_set(items, args.out)} ({len(items)} items)")
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
