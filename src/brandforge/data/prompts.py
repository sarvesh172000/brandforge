"""Seeded prompt-set generation (docs/02 §3.2).

Produces `prompts/{val,test}_{brand}.jsonl`. These files are committed and are
the fixed input to every generated set, so that base, LoRA and LCM runs compare
on the same prompts with the same seeds (hard rule 5).

**The trigger is not stored in `prompt`.** Each record holds the trigger-free
text plus the brand's trigger as a separate field, and `prompt_for_mode()`
assembles what a given mode actually sends:

* `base`  -> `prompt` unchanged. The base model has never seen the trigger, so
  feeding it one would only waste tokens and handicap the baseline.
* `lora`, `lora_lcm` -> `"<trigger>, <prompt>"`.

CLIPScore is computed against `prompt` in every mode (docs/02 §3.5), which is
the other reason the trigger lives outside the text rather than being baked in:
one canonical string, no drift between what is generated and what is scored.

**Splits are sacred** (hard rule 4). Val and test share no prompt, and a prompt
whose (subject, setting) pair appears in a training caption is rejected outright
so that "200 unseen prompts" means it. The overlap check needs the training
captions, so without them generation refuses rather than quietly emitting an
unverified set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, METADATA_NAME, BrandKit, load_config, load_kit

SLOT_ORDER = ("subject", "setting", "composition", "lighting")
OUT_DIR = Path("prompts")
SPLITS = ("val", "test")

# docs/02 §3.2: the slot space must be at least this many times the number of
# prompts drawn from it, or val and test end up near-duplicates of each other.
HEADROOM_FACTOR = 10
SEED_MAX = 2**31 - 1
# Give up rather than loop forever if rejection leaves too little of the space.
MAX_DRAW_FACTOR = 400

_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Prompt:
    """One prompt and everything needed to reproduce the image from it."""

    id: str
    brand: str
    split: str
    subject: str
    setting: str
    composition: str
    lighting: str
    prompt: str
    trigger: str
    negative_prompt: str
    seeds: list[int] = field(default_factory=list)
    overlap_checked: bool = True

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def prompt_for_mode(record: Prompt | dict, mode: str) -> str:
    """The text actually sent to the pipeline for `mode` (see module docstring).

    `prompt_extra` is an optional request-time addition -- the regenerate loop
    appends the brand's palette words after a palette failure (docs/02 §3.7).
    It is deliberately *not* a field of `Prompt` and never reaches
    `prompts/*.jsonl`: `record["prompt"]` stays the original request, because
    that is the text CLIPScore is measured against. Fold the fix into it and
    the evaluator would be grading the image against our own patch.
    """
    text = record.prompt if isinstance(record, Prompt) else record["prompt"]
    trigger = record.trigger if isinstance(record, Prompt) else record["trigger"]
    extra = "" if isinstance(record, Prompt) else (record.get("prompt_extra") or "")
    body = f"{text}, {extra}" if extra else text
    if mode == "base":
        return body
    if mode in ("lora", "lora_lcm"):
        return f"{trigger}, {body}"
    raise ValueError(f"unknown mode {mode!r}; expected base, lora or lora_lcm")


# --------------------------------------------------------------------------- #
# slots
# --------------------------------------------------------------------------- #
def load_slots(brand_id: str, brands_dir: Path = BRANDS_DIR) -> dict[str, list[str]]:
    path = brands_dir / brand_id / "prompt_slots.yaml"
    if not path.exists():
        raise ValueError(f"no prompt_slots.yaml at {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    slots: dict[str, list[str]] = {}
    for key in SLOT_ORDER:
        values = raw.get(key)
        if not values:
            raise ValueError(f"{path} has no entries for slot {key!r}")
        if len(values) != len({v.strip().lower() for v in values}):
            raise ValueError(f"{path} slot {key!r} repeats a value")
        slots[key] = [str(v).strip() for v in values]
    return slots


def slot_space(slots: dict[str, list[str]]) -> int:
    """How many distinct prompts the vocabularies can produce."""
    total = 1
    for key in SLOT_ORDER:
        total *= len(slots[key])
    return total


def check_headroom(slots: dict[str, list[str]], n_prompts: int) -> None:
    """docs/02 §3.2 headroom rule. Raises if the vocabularies are too small."""
    space = slot_space(slots)
    required = HEADROOM_FACTOR * n_prompts
    if space < required:
        sizes = ", ".join(f"{k}={len(slots[k])}" for k in SLOT_ORDER)
        raise ValueError(
            f"slot space is {space:,} ({sizes}) but {n_prompts} prompts need at least "
            f"{required:,} ({HEADROOM_FACTOR}x). Widen the vocabularies: drawing a large "
            "share of the space makes val and test near-duplicates and flatters any "
            "threshold tuned on val."
        )


# --------------------------------------------------------------------------- #
# training-caption overlap
# --------------------------------------------------------------------------- #
def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _contains(haystack: list[str], needle: list[str]) -> bool:
    """Token-sequence containment, so 'shoe' does not match inside 'shoebox'."""
    if not needle or len(needle) > len(haystack):
        return False
    first = needle[0]
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i] == first and haystack[i:i + len(needle)] == needle:
            return True
    return False


def load_training_captions(brand_id: str, brands_dir: Path = BRANDS_DIR) -> list[str]:
    """Captions from `brands/<id>/train/metadata.jsonl`, or [] if there are none."""
    path = brands_dir / brand_id / "train" / METADATA_NAME
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = str(row.get("text", "")).strip()
        if text:
            out.append(text)
    return out


def overlaps_training(subject: str, setting: str, caption_tokens: list[list[str]]) -> bool:
    """True when one training caption contains both the subject and the setting.

    docs/02 §3.2 rejects the (subject, setting) pair rather than the whole
    prompt: those two slots carry the content a LoRA could have memorised, while
    composition and lighting are treatment and recur across the training set by
    design.
    """
    subject_tokens = _tokens(subject)
    setting_tokens = _tokens(setting)
    return any(
        _contains(tokens, subject_tokens) and _contains(tokens, setting_tokens) for tokens in caption_tokens
    )


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
def _seeds_for(brand_id: str, split: str, index: int, master_seed: int, n: int) -> list[int]:
    """Seeds derived from (brand, split, index), not from draw order.

    Stable under reordering or regeneration of other prompts, so re-running with
    a widened vocabulary does not silently reseed the prompts that survived.
    """
    key = f"{master_seed}/{brand_id}/{split}/{index}".encode()
    digest = hashlib.blake2b(key, digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "big"))
    return [int(x) for x in rng.integers(0, SEED_MAX, size=n)]


def _decode(index: int, sizes: list[int]) -> tuple[int, ...]:
    out = []
    for size in reversed(sizes):
        index, rem = divmod(index, size)
        out.append(rem)
    return tuple(reversed(out))


def generate_for_brand(
    kit: BrandKit,
    slots: dict[str, list[str]],
    captions: list[str],
    *,
    n_val: int,
    n_test: int,
    seeds_per_prompt: int,
    seed: int,
    overlap_checked: bool = True,
) -> dict[str, list[Prompt]]:
    """Draw `n_val` + `n_test` distinct, non-overlapping prompts for one brand."""
    n_total = n_val + n_test
    check_headroom(slots, n_total)

    sizes = [len(slots[k]) for k in SLOT_ORDER]
    space = slot_space(slots)
    caption_tokens = [_tokens(c) for c in captions]

    rng = np.random.default_rng([seed, int.from_bytes(kit.id.encode(), "big")])
    chosen: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    rejected = 0
    draws = 0
    cap = MAX_DRAW_FACTOR * n_total

    while len(chosen) < n_total:
        draws += 1
        if draws > cap:
            raise ValueError(
                f"brand {kit.id}: only found {len(chosen)} of {n_total} usable prompts in "
                f"{draws:,} draws over a space of {space:,} ({rejected:,} rejected as "
                "overlapping training captions). Widen the slot vocabularies."
            )
        combo = _decode(int(rng.integers(0, space)), sizes)
        if combo in seen:
            continue
        seen.add(combo)
        subject = slots["subject"][combo[0]]
        setting = slots["setting"][combo[1]]
        if caption_tokens and overlaps_training(subject, setting, caption_tokens):
            rejected += 1
            continue
        chosen.append(combo)

    out: dict[str, list[Prompt]] = {}
    cursor = 0
    for split, count in (("val", n_val), ("test", n_test)):
        records = []
        for i in range(count):
            combo = chosen[cursor]
            cursor += 1
            subject, setting, composition, lighting = (slots[k][combo[j]] for j, k in enumerate(SLOT_ORDER))
            records.append(
                Prompt(
                    id=f"{split}_{kit.id}_{i:04d}",
                    brand=kit.id,
                    split=split,
                    subject=subject,
                    setting=setting,
                    composition=composition,
                    lighting=lighting,
                    prompt=f"{subject}, {setting}, {composition}, {lighting}",
                    trigger=kit.trigger,
                    negative_prompt=kit.default_negative_prompt,
                    seeds=_seeds_for(kit.id, split, i, seed, seeds_per_prompt),
                    overlap_checked=overlap_checked,
                )
            )
        out[split] = records
    return out


def write_jsonl(path: Path, records: list[Prompt]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.to_json() + "\n" for r in records))
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build(
    brands_dir: Path = BRANDS_DIR,
    config_path: Path = CONFIG_PATH,
    out_dir: Path = OUT_DIR,
    *,
    allow_missing_captions: bool = False,
) -> dict[str, Path]:
    config = load_config(config_path)
    prompt_cfg = config.get("prompts") or {}
    n_val = int(prompt_cfg.get("n_val", 40))
    n_test = int(prompt_cfg.get("n_test", 200))
    seeds_per_prompt = int(prompt_cfg.get("seeds_per_prompt", 3))
    seed = int(prompt_cfg.get("seed", 0))

    written: dict[str, Path] = {}
    for brand_id in config.get("brands") or []:
        kit = load_kit(brand_id, brands_dir)
        slots = load_slots(brand_id, brands_dir)
        captions = load_training_captions(brand_id, brands_dir)
        if not captions:
            if not allow_missing_captions:
                raise ValueError(
                    f"brand {brand_id}: no training captions at "
                    f"{brands_dir / brand_id / 'train' / METADATA_NAME}, so the (subject, setting) "
                    "overlap check cannot run. Build the kit first (docs/03 §3), or pass "
                    "--allow-missing-captions to emit an unverified set for scaffolding."
                )
            print(f"WARNING brand {brand_id}: no training captions; prompts are NOT overlap-checked")
        sets = generate_for_brand(
            kit,
            slots,
            captions,
            n_val=n_val,
            n_test=n_test,
            seeds_per_prompt=seeds_per_prompt,
            seed=seed,
            overlap_checked=bool(captions),
        )
        for split, records in sets.items():
            path = write_jsonl(out_dir / f"{split}_{brand_id}.jsonl", records)
            written[f"{split}_{brand_id}"] = path
            print(f"wrote {path} ({len(records)} prompts, slot space {slot_space(slots):,})")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the val/test prompt sets (docs/02 §3.2).")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--allow-missing-captions",
        action="store_true",
        help="emit prompts even though the training-caption overlap check cannot run",
    )
    args = parser.parse_args(argv)
    try:
        build(args.brands_dir, args.config, args.out_dir, allow_missing_captions=args.allow_missing_captions)
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
