"""Brand kit loading and validation (docs/02 §2 and §3.1).

`make check-data` is the only gate between a brand kit and the GPU hours spent
training on it, so every check here fails loudly rather than warning. Two hard
rules from CLAUDE.md are enforced in this file and nowhere else:

* **Rule 2, rights-cleared data only.** An image without a `provenance.csv` row
  carrying source, license, author and date is refused. The license must be in
  `LICENSE_ALLOW_LIST`.
* **Rule 3, no real brands.** A kit that still holds scaffold placeholders is
  refused, because otherwise "the brand name is fictional" rests on someone
  having remembered to change it.

Findings come in two levels. An `error` fails the run; a `warning` is printed
and does not. Only heuristics warn -- anything with a definite answer errors.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import imagehash
import numpy as np
import yaml
from PIL import Image
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from brandforge.common.manifest import write_result

BRANDS_DIR = Path("brands")
CONFIG_PATH = Path("configs/default.yaml")

LICENSE_ALLOW_LIST = ("own_photo", "CC0", "PDM", "generated_by_me")
PROVENANCE_COLUMNS = ("file_name", "source", "license", "author", "url_or_note", "date_added")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
METADATA_NAME = "metadata.jsonl"
SLOT_KEYS = ("subject", "setting", "composition", "lighting")

MIN_SHORT_SIDE = 1024
PALETTE_WEIGHT_TOLERANCE = 0.01
PHASH_DUPLICATE_DISTANCE = 5
GENERATED_SHARE_WARN = 0.25

# Mean absolute difference between an image and a half-scale bicubic round trip.
# Measured on synthetic 1024px references: genuine captures score 6.9-7.2, while
# the same image upscaled from 512/384/256/128px scores 1.25/0.89/0.52/0.18. A
# threshold of 2.0 separates them with room to spare. It only ever warns: a
# legitimately smooth image (clear sky, studio backdrop) scores ~0.1 and is
# indistinguishable from an upscale by this measure.
UPSCALE_DETAIL_THRESHOLD = 2.0

PLACEHOLDER_PATTERN = re.compile(r"CHANGE[-_ ]?ME|^TODO$|^FIXME$|^TBD$|^$", re.IGNORECASE)

# The palettes the scaffold ships with. An exact match only warns: these are
# plausible colors, so a kit that genuinely chose them must not be blocked. The
# fields that reliably show an unedited scaffold are display_name and trigger,
# and those are errors.
TEMPLATE_PALETTES = {
    "a": ("#0B3D91", "#FC3D21", "#F5F1E8", "#1B1B1B"),
    "b": ("#E8A33D", "#C2573A", "#EBD9B4", "#2E6F73"),
}
HEX_PATTERN = re.compile(r"^#[0-9A-Fa-f]{6}$")


# --------------------------------------------------------------------------- #
# schema
# --------------------------------------------------------------------------- #
class PaletteColor(BaseModel):
    """One brand color and the share of the frame it is meant to occupy."""

    hex: str
    weight: float = Field(gt=0.0, le=1.0)

    @field_validator("hex")
    @classmethod
    def _well_formed_hex(cls, v: str) -> str:
        if not HEX_PATTERN.match(v):
            raise ValueError(f"{v!r} is not a #RRGGBB hex color")
        return v.upper()


class BrandKit(BaseModel):
    """`brands/<id>/brand.yaml`, validated."""

    id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    trigger: str = Field(min_length=1)
    industry: str = Field(min_length=1)
    palette: list[PaletteColor] = Field(min_length=4, max_length=6)
    palette_words: list[str] = Field(min_length=4, max_length=6)
    imagery_rules: list[str] = Field(min_length=1)
    negative_rules: list[str] = Field(min_length=1)
    default_negative_prompt: str = Field(min_length=1)

    @model_validator(mode="after")
    def _cross_field_checks(self) -> BrandKit:
        if len(self.palette_words) != len(self.palette):
            raise ValueError(
                f"palette_words has {len(self.palette_words)} entries but palette has "
                f"{len(self.palette)}; the loop appends palette_words positionally on a "
                "palette failure (docs/02 §3.7), so they must correspond"
            )
        total = sum(c.weight for c in self.palette)
        if abs(total - 1.0) > PALETTE_WEIGHT_TOLERANCE:
            raise ValueError(
                f"palette weights sum to {total:.3f}, expected 1.0 +/- "
                f"{PALETTE_WEIGHT_TOLERANCE}: they are intended shares of the frame"
            )
        if len({c.hex for c in self.palette}) != len(self.palette):
            raise ValueError("palette contains a repeated color")
        return self

    @property
    def palette_hex(self) -> list[str]:
        """Palette as plain hex strings, for `eval.palette.palette_adherence`."""
        return [c.hex for c in self.palette]


@dataclass(frozen=True)
class Finding:
    level: str  # "error" | "warning"
    kind: str
    detail: str
    brand: str | None = None
    path: str | None = None

    def __str__(self) -> str:
        where = f" [{self.path}]" if self.path else ""
        return f"{self.kind}: {self.detail}{where}"


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def is_placeholder(value: str) -> bool:
    """True when a field still holds a scaffold value rather than a real one."""
    return bool(PLACEHOLDER_PATTERN.search(value.strip()))


def placeholder_findings(kit: BrandKit) -> list[Finding]:
    """Hard rule 3: refuse a kit that has not actually been filled in."""
    out = []
    for field_name in ("display_name", "trigger", "industry"):
        value = getattr(kit, field_name)
        if is_placeholder(value):
            out.append(
                Finding(
                    "error",
                    "placeholder",
                    f"{field_name} is still the scaffold value {value!r}; set a real "
                    "value (and confirm the brand name is not a real brand)",
                    kit.id,
                )
            )
    for i, word in enumerate(kit.palette_words):
        if is_placeholder(word):
            out.append(
                Finding("error", "placeholder", f"palette_words[{i}] is empty or a placeholder", kit.id)
            )
    if tuple(kit.palette_hex) == TEMPLATE_PALETTES.get(kit.id):
        out.append(
            Finding(
                "warning",
                "template-palette",
                "palette is exactly the scaffold's, which usually means brand.yaml was not "
                "edited; if these really are the brand's colors, ignore this",
                kit.id,
            )
        )
    return out


def load_kit(brand_id: str, brands_dir: Path = BRANDS_DIR, *, allow_placeholders: bool = False) -> BrandKit:
    """Load and validate one `brand.yaml`.

    Raises `ValueError` on a malformed or unfilled kit, so no caller can quietly
    generate images for a brand that is still called "CHANGE-ME".
    """
    path = brands_dir / brand_id / "brand.yaml"
    if not path.exists():
        raise ValueError(f"no brand.yaml at {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        # ValueError, not TypeError: load_kit's contract is that every way a kit can
        # be wrong surfaces as ValueError, so callers need one except clause.
        raise ValueError(f"{path} does not contain a YAML mapping")  # noqa: TRY004
    try:
        kit = BrandKit.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"{path} is invalid:\n{exc}") from exc
    if kit.id != brand_id:
        raise ValueError(f"{path} declares id {kit.id!r} but lives in brands/{brand_id}/")
    if not allow_placeholders:
        found = [f for f in placeholder_findings(kit) if f.level == "error"]
        if found:
            raise ValueError(f"{path} still holds scaffold placeholders:\n" + "\n".join(f"  {f}" for f in found))
    return kit


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    if not config_path.exists():
        raise ValueError(f"no config at {config_path}")
    return yaml.safe_load(config_path.read_text()) or {}


def discover_brands(brands_dir: Path = BRANDS_DIR) -> list[str]:
    if not brands_dir.is_dir():
        return []
    return sorted(p.name for p in brands_dir.iterdir() if p.is_dir() and (p / "brand.yaml").exists())


# --------------------------------------------------------------------------- #
# image checks
# --------------------------------------------------------------------------- #
def detail_score(img: Image.Image) -> float:
    """Mean absolute difference against a half-scale bicubic round trip.

    A genuine capture carries high-frequency detail that a downsample destroys,
    so the round trip changes it a lot. An image that was already upscaled has
    little such detail left to lose. See `UPSCALE_DETAIL_THRESHOLD`.
    """
    grey = img.convert("L")
    if grey.width < 2 or grey.height < 2:
        return 0.0
    small = grey.resize((grey.width // 2, grey.height // 2), Image.BICUBIC)
    back = small.resize(grey.size, Image.BICUBIC)
    a = np.asarray(grey, dtype=np.float32)
    b = np.asarray(back, dtype=np.float32)
    return float(np.abs(a - b).mean())


def _image_files(train_dir: Path) -> list[Path]:
    return sorted(p for p in train_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


# --------------------------------------------------------------------------- #
# per-brand validation
# --------------------------------------------------------------------------- #
def _check_train_dir(brand_id: str, train_dir: Path) -> list[Finding]:
    """docs/02 §2: train/ holds only images and metadata.jsonl, so that the
    diffusers ImageFolder loader never sees brand.yaml or provenance.csv."""
    if not train_dir.is_dir():
        return [
            Finding(
                "error",
                "no-train-dir",
                f"brands/{brand_id}/train/ does not exist; add the graded, captioned "
                "images (docs/03 §3) before anything downstream is valid",
                brand_id,
                str(train_dir),
            )
        ]
    out: list[Finding] = []
    for entry in sorted(train_dir.iterdir()):
        if entry.is_dir():
            out.append(Finding("error", "train-stray", f"train/ contains a subdirectory {entry.name!r}", brand_id, str(entry)))
        elif entry.name != METADATA_NAME and entry.suffix.lower() not in IMAGE_SUFFIXES:
            out.append(
                Finding(
                    "error",
                    "train-stray",
                    f"train/ contains {entry.name!r}, which is neither an image nor "
                    f"{METADATA_NAME}; the ImageFolder loader must see nothing else",
                    brand_id,
                    str(entry),
                )
            )
    if not _image_files(train_dir):
        out.append(Finding("error", "no-images", "train/ holds no images", brand_id, str(train_dir)))
    return out


def _load_captions(brand_id: str, train_dir: Path) -> tuple[dict[str, str], list[Finding]]:
    path = train_dir / METADATA_NAME
    if not path.exists():
        return {}, [
            Finding("error", "no-metadata", f"{METADATA_NAME} is missing; diffusers' ImageFolder loader requires it", brand_id, str(path))
        ]
    captions: dict[str, str] = {}
    out: list[Finding] = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            out.append(Finding("error", "metadata-parse", f"line {lineno} is not valid JSON ({exc.msg})", brand_id, str(path)))
            continue
        if not isinstance(row, dict) or "file_name" not in row or "text" not in row:
            out.append(Finding("error", "metadata-schema", f"line {lineno} needs both 'file_name' and 'text'", brand_id, str(path)))
            continue
        name, text = str(row["file_name"]), str(row["text"]).strip()
        if name in captions:
            out.append(Finding("error", "metadata-duplicate", f"{name!r} has more than one caption", brand_id, str(path)))
        if not text:
            out.append(Finding("error", "caption-empty", f"{name!r} has an empty caption", brand_id, str(path)))
        captions[name] = text
    return captions, out


def _load_provenance(brand_id: str, brand_dir: Path) -> tuple[dict[str, dict], list[Finding]]:
    path = brand_dir / "provenance.csv"
    if not path.exists():
        return {}, [Finding("error", "no-provenance", "provenance.csv is missing (hard rule 2)", brand_id, str(path))]
    out: list[Finding] = []
    rows: dict[str, dict] = {}
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        header = tuple(reader.fieldnames or ())
        if header != PROVENANCE_COLUMNS:
            return {}, [
                Finding(
                    "error",
                    "provenance-header",
                    f"columns are {list(header)}, expected {list(PROVENANCE_COLUMNS)}",
                    brand_id,
                    str(path),
                )
            ]
        for lineno, row in enumerate(reader, start=2):
            name = (row.get("file_name") or "").strip()
            if not name:
                out.append(Finding("error", "provenance-row", f"line {lineno} has no file_name", brand_id, str(path)))
                continue
            if name in rows:
                out.append(Finding("error", "provenance-row", f"{name!r} has more than one row", brand_id, str(path)))
            rows[name] = row
            licence = (row.get("license") or "").strip()
            if licence not in LICENSE_ALLOW_LIST:
                out.append(
                    Finding(
                        "error",
                        "license",
                        f"{name!r} has license {licence!r}; allowed: {', '.join(LICENSE_ALLOW_LIST)}",
                        brand_id,
                        str(path),
                    )
                )
            for field_name in ("source", "author", "date_added"):
                if not (row.get(field_name) or "").strip():
                    out.append(Finding("error", "provenance-row", f"{name!r} has an empty {field_name}", brand_id, str(path)))
            stamp = (row.get("date_added") or "").strip()
            if stamp:
                try:
                    date.fromisoformat(stamp)
                except ValueError:
                    out.append(Finding("error", "provenance-row", f"{name!r} has date_added {stamp!r}, expected YYYY-MM-DD", brand_id, str(path)))
    return rows, out


def check_brand(brand_id: str, brands_dir: Path = BRANDS_DIR) -> tuple[list[Finding], dict]:
    """Validate one brand kit. Returns (findings, stats)."""
    brand_dir = brands_dir / brand_id
    findings: list[Finding] = []
    stats: dict = {"n_images": 0, "license_counts": {}}

    try:
        kit = load_kit(brand_id, brands_dir, allow_placeholders=True)
    except ValueError as exc:
        return [Finding("error", "brand-yaml", str(exc), brand_id, str(brand_dir / "brand.yaml"))], stats
    findings += placeholder_findings(kit)

    slots_path = brand_dir / "prompt_slots.yaml"
    if not slots_path.exists():
        findings.append(Finding("error", "no-prompt-slots", "prompt_slots.yaml is missing (docs/02 §2)", brand_id, str(slots_path)))
    else:
        slots = yaml.safe_load(slots_path.read_text()) or {}
        missing = [k for k in SLOT_KEYS if not slots.get(k)]
        if missing:
            findings.append(Finding("error", "prompt-slots", f"prompt_slots.yaml has no entries for {', '.join(missing)}", brand_id, str(slots_path)))

    train_dir = brand_dir / "train"
    findings += _check_train_dir(brand_id, train_dir)
    if not train_dir.is_dir():
        return findings, stats

    images = _image_files(train_dir)
    captions, caption_findings = _load_captions(brand_id, train_dir)
    provenance, provenance_findings = _load_provenance(brand_id, brand_dir)
    findings += caption_findings + provenance_findings

    image_names = {p.name for p in images}
    for name in sorted(image_names - captions.keys()):
        findings.append(Finding("error", "caption-missing", f"{name!r} has no caption in {METADATA_NAME}", brand_id))
    for name in sorted(captions.keys() - image_names):
        findings.append(Finding("error", "caption-orphan", f"{METADATA_NAME} captions {name!r}, which is not in train/", brand_id))
    for name in sorted(image_names - provenance.keys()):
        findings.append(
            Finding("error", "provenance-missing", f"{name!r} has no provenance.csv row; it cannot be used (hard rule 2)", brand_id)
        )
    for name in sorted(provenance.keys() - image_names):
        findings.append(Finding("warning", "provenance-orphan", f"provenance.csv has a row for {name!r}, which is not in train/", brand_id))

    for name in sorted(image_names & captions.keys()):
        if kit.trigger.lower() not in captions[name].lower():
            findings.append(
                Finding(
                    "error",
                    "caption-trigger",
                    f"{name!r} caption does not contain the trigger {kit.trigger!r}; the LoRA "
                    "would have nothing to bind the style to (docs/03 §6)",
                    brand_id,
                )
            )

    hashes: dict[str, imagehash.ImageHash] = {}
    for path in images:
        try:
            with Image.open(path) as img:
                img.load()
                short_side = min(img.width, img.height)
                if short_side < MIN_SHORT_SIDE:
                    findings.append(
                        Finding(
                            "error",
                            "resolution",
                            f"{path.name} is {img.width}x{img.height}; the short side must be >= {MIN_SHORT_SIDE}px",
                            brand_id,
                            str(path),
                        )
                    )
                score = detail_score(img)
                if score < UPSCALE_DETAIL_THRESHOLD:
                    findings.append(
                        Finding(
                            "warning",
                            "possibly-upscaled",
                            f"{path.name} has little high-frequency detail (score {score:.2f} < "
                            f"{UPSCALE_DETAIL_THRESHOLD}), which is what an upscaled image looks "
                            "like; a genuinely smooth image scores low too, so check it by eye",
                            brand_id,
                            str(path),
                        )
                    )
                hashes[path.name] = imagehash.phash(img)
        except OSError as exc:
            findings.append(Finding("error", "unreadable", f"{path.name} cannot be opened: {exc}", brand_id, str(path)))

    names = sorted(hashes)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            distance = hashes[left] - hashes[right]
            if distance <= PHASH_DUPLICATE_DISTANCE:
                findings.append(
                    Finding(
                        "error",
                        "duplicate",
                        f"{left} and {right} are near-identical (perceptual hash distance "
                        f"{distance} <= {PHASH_DUPLICATE_DISTANCE})",
                        brand_id,
                    )
                )

    licence_counts = Counter((provenance[n].get("license") or "").strip() for n in sorted(image_names & provenance.keys()))
    generated = licence_counts.get("generated_by_me", 0)
    if images and generated / len(images) > GENERATED_SHARE_WARN:
        findings.append(
            Finding(
                "warning",
                "generated-share",
                f"{generated}/{len(images)} images are generated_by_me "
                f"({generated / len(images):.0%} > {GENERATED_SHARE_WARN:.0%}); docs/03 §3 caps this "
                "and asks you to note it in the README",
                brand_id,
            )
        )

    stats = {"n_images": len(images), "license_counts": dict(sorted(licence_counts.items())), "phashes": hashes}
    return findings, stats


def check_all(brands_dir: Path = BRANDS_DIR, config_path: Path = CONFIG_PATH) -> tuple[list[Finding], dict]:
    """Validate every kit plus the config fields that kits depend on."""
    findings: list[Finding] = []
    per_brand: dict[str, dict] = {}

    try:
        config = load_config(config_path)
    except ValueError as exc:
        config = {}
        findings.append(Finding("error", "config", str(exc), None, str(config_path)))

    if config.get("gpu_usd_per_hour") is None:
        findings.append(
            Finding(
                "error",
                "config",
                "gpu_usd_per_hour is null; set what you actually pay, or B5's dollars per "
                "accepted image cannot be reported and you only find out after the GPU spend",
                None,
                str(config_path),
            )
        )

    declared = config.get("brands") or []
    discovered = discover_brands(brands_dir)
    for brand_id in declared:
        if brand_id not in discovered:
            findings.append(Finding("error", "missing-brand", f"config lists brand {brand_id!r} but brands/{brand_id}/brand.yaml does not exist", brand_id))
    for brand_id in discovered:
        if declared and brand_id not in declared:
            findings.append(Finding("warning", "undeclared-brand", f"brands/{brand_id}/ exists but config's brands list omits it", brand_id))

    for brand_id in discovered:
        brand_findings, stats = check_brand(brand_id, brands_dir)
        findings += brand_findings
        per_brand[brand_id] = stats

    # The same image in two kits would quietly couple the brands the whole project
    # is built to keep separate, so it is an error rather than a warning.
    ids = sorted(per_brand)
    for i, left in enumerate(ids):
        for right in ids[i + 1:]:
            for lname, lhash in (per_brand[left].get("phashes") or {}).items():
                for rname, rhash in (per_brand[right].get("phashes") or {}).items():
                    if lhash - rhash <= PHASH_DUPLICATE_DISTANCE:
                        findings.append(
                            Finding(
                                "error",
                                "cross-brand-duplicate",
                                f"brands/{left}/train/{lname} and brands/{right}/train/{rname} are "
                                "near-identical; the two kits must not share images",
                            )
                        )

    counts = {b: s["n_images"] for b, s in per_brand.items()}
    licences: Counter = Counter()
    for s in per_brand.values():
        licences.update(s.get("license_counts") or {})
    metrics = {
        "images_per_brand": counts,
        "images_per_brand_min": min(counts.values()) if counts else 0,
        "license_counts": dict(sorted(licences.items())),
        "n_brands": len(per_brand),
    }
    return findings, metrics


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def format_report(findings: list[Finding], metrics: dict) -> str:
    errors = [f for f in findings if f.level == "error"]
    warnings = [f for f in findings if f.level == "warning"]
    lines: list[str] = []

    for level, group in (("error", errors), ("warning", warnings)):
        if not group:
            continue
        lines.append(f"{len(group)} {level}{'s' if len(group) != 1 else ''}:")
        by_brand: dict[str, list[Finding]] = {}
        for f in group:
            by_brand.setdefault(f.brand or "(config)", []).append(f)
        for brand in sorted(by_brand):
            lines.append(f"  {brand}")
            for f in by_brand[brand]:
                lines.append(f"    - {f}")
        lines.append("")

    counts = metrics.get("images_per_brand") or {}
    if counts:
        lines.append("images per brand: " + ", ".join(f"{b}={n}" for b, n in sorted(counts.items())))
    if metrics.get("license_counts"):
        lines.append("licenses: " + ", ".join(f"{k}={v}" for k, v in metrics["license_counts"].items()))
    lines.append("FAIL" if errors else "OK")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the brand kits (docs/02 §3.1).")
    parser.add_argument("--check", action="store_true", help="run every validation and exit non-zero on any error")
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--no-write", action="store_true", help="do not write results/kit_stats.json")
    args = parser.parse_args(argv)

    findings, metrics = check_all(args.brands_dir, args.config)
    print(format_report(findings, metrics))

    errors = [f for f in findings if f.level == "error"]
    if errors:
        # Deliberately no kit_stats.json: numbers from an invalid kit are not results.
        return 1
    if not args.no_write:
        config = load_config(args.config)
        path = write_result("kit_stats", metrics, config)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
