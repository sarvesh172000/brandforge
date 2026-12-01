"""Read `results/*.json` and render it for humans (T13, docs/04 §6, docs/01 §B).

Hard rule 1 allows exactly one route for a metric to reach a document: a file
written by `write_result()`, read back here. So nothing in this module computes
a statistic -- it loads, checks and formats.

One thing it *does* decide, deliberately. The acceptance targets in docs/01 §B
are verdicts about numbers ("LoRA raises the pass rate by >= 20 points, CI
excludes 0"), and a verdict typed by hand into a README is exactly the claim
that drifts away from the data it is supposed to describe. The thresholds live
in `TARGETS` and the verdict is recomputed from the JSON every time the report
is built, so "met" can never outlive the number that earned it.

A metric no run has produced renders as an em dash, and `missing_report()`
names the command that would produce it -- the second half of hard rule 1.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

RESULTS_DIR = Path("results")
MISSING = "—"

#: Result file (prefix, first match wins) -> the command that writes it. Used
#: by `missing_report()`, so an absent number always comes with its recipe.
PRODUCED_BY: tuple[tuple[str, str], ...] = (
    ("kit_stats", "make check-data"),
    ("ckpt_selection", "make select"),
    ("scores_", "make score"),
    ("evaluator_params", "make calibrate"),
    ("evaluator_agreement", "make calibrate"),
    ("lora_vs_base", "make calibrate"),
    ("loop", "make loop"),
    ("spotcheck", "make spotcheck"),
    ("fast_path", "make fast-path"),
    ("leakage", "make leakage"),
    ("c2pa", "make sign"),
    ("neardup", "make neardup"),
)

#: Files that are inputs to the next run rather than measurements. They carry no
#: `metrics` key and are skipped by the report (see `scripts/make_report.py`).
NOT_A_RESULT = ("evaluator_params",)


def produced_by(name: str) -> str:
    for prefix, command in PRODUCED_BY:
        if name.startswith(prefix):
            return command
    return "unknown"


# --------------------------------------------------------------------------- #
# Loading


@dataclass(frozen=True)
class Results:
    """Every `results/*.json`, loaded once, addressed by dotted path."""

    payloads: dict[str, dict]
    results_dir: Path = RESULTS_DIR

    @classmethod
    def load(cls, results_dir: Path = RESULTS_DIR) -> Results:
        results_dir = Path(results_dir)
        payloads: dict[str, dict] = {}
        if results_dir.is_dir():
            for path in sorted(results_dir.glob("*.json")):
                try:
                    payload = json.loads(path.read_text())
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} is not valid JSON: {exc}") from exc
                if isinstance(payload, dict):
                    payloads[path.stem] = payload
        return cls(payloads, results_dir)

    @property
    def names(self) -> list[str]:
        """Names of real result files -- the ones carrying metrics."""
        return sorted(n for n, p in self.payloads.items() if isinstance(p.get("metrics"), dict))

    def has(self, name: str) -> bool:
        return name in self.names

    def metrics(self, name: str) -> dict | None:
        payload = self.payloads.get(name)
        if not isinstance(payload, dict):
            return None
        metrics = payload.get("metrics")
        return metrics if isinstance(metrics, dict) else None

    def manifest(self, name: str) -> dict:
        payload = self.payloads.get(name) or {}
        manifest = payload.get("manifest")
        return manifest if isinstance(manifest, dict) else {}

    def get(self, dotted: str, default: Any = None) -> Any:
        """`get("loop_macro.accept_within_3.point")`, None-safe at every level."""
        head, _, rest = dotted.partition(".")
        current: Any = self.metrics(head)
        if current is None:
            return default
        for part in filter(None, rest.split(".")):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default
        return current if current is not None else default

    def brands(self, configured: Sequence[str] | None = None) -> list[str]:
        """Brands to report on: the configured ones, else whatever results exist.

        Falling back to the file names matters when the report runs somewhere the
        config is not readable; a brand with results is a brand to report.
        """
        if configured:
            return list(configured)
        found = {
            name.rsplit("_", 1)[-1]
            for name in self.names
            if name.startswith(("lora_vs_base_", "loop_")) and not name.endswith("_macro")
        }
        return sorted(found)

    def provenance(self) -> list[dict]:
        """One row per result file: which commit and when, for the report footer."""
        rows = []
        for name in self.names:
            man = self.manifest(name)
            rows.append(
                {
                    "result": name,
                    "commit": man.get("git_commit"),
                    "dirty": bool(man.get("git_dirty")),
                    "timestamp_utc": man.get("timestamp_utc"),
                    "gpu": man.get("gpu"),
                    "config_hash": man.get("config_hash"),
                }
            )
        return rows

    def consistency_warnings(self) -> list[str]:
        """Reasons the numbers in this report may not describe one single system.

        Results accumulate over days of running things. A README table that mixes
        a pass rate from one commit with a loop metric from another, or quotes a
        number produced from a dirty tree, is not reproducible, and nothing else
        in the pipeline would notice.
        """
        rows = self.provenance()
        if not rows:
            return []
        warnings = []
        commits = {r["commit"] for r in rows if r["commit"]}
        if len(commits) > 1:
            short = ", ".join(sorted(c[:8] for c in commits))
            warnings.append(f"results come from {len(commits)} different commits ({short})")
        dirty = sorted(r["result"] for r in rows if r["dirty"])
        if dirty:
            warnings.append(f"produced from a dirty working tree: {', '.join(dirty)}")
        hashes = {r["config_hash"] for r in rows if r["config_hash"]}
        if len(hashes) > 1:
            warnings.append(f"results span {len(hashes)} different config hashes")
        return warnings


# --------------------------------------------------------------------------- #
# Formatting


def _point(value: Any) -> float | None:
    """The headline number of a stats dict, or the number itself."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for key in ("point", "diff", "value"):
            if isinstance(value.get(key), (int, float)):
                return float(value[key])
    return None


def fmt_value(value: Any, *, scale: float = 1.0, digits: int = 1, unit: str = "", sign: bool = False) -> str:
    point = _point(value)
    if point is None:
        return MISSING
    spec = f"{{:{'+' if sign else ''}.{digits}f}}"
    return spec.format(point * scale) + unit


def fmt_ci(
    value: Any,
    *,
    scale: float = 1.0,
    digits: int = 0,
    unit: str = "",
    sign: bool = False,
) -> str:
    """`62% [54, 70]`. Every rate in this project carries an interval (docs/04 §4)."""
    point = _point(value)
    if point is None:
        return MISSING
    head = fmt_value(point, scale=scale, digits=digits, unit=unit, sign=sign)
    if not isinstance(value, dict):
        return head
    low, high = value.get("low"), value.get("high")
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        return head
    spec = f"{{:.{digits}f}}"
    return f"{head} [{spec.format(low * scale)}, {spec.format(high * scale)}]"


def fmt_pass_arrow(base: Any, lora: Any, diff: Any) -> str:
    """`18% → 62% (+44 pts [33, 54])` -- the docs/04 §6 pass-rate cell."""
    if _point(base) is None or _point(lora) is None:
        return MISSING
    cell = f"{fmt_value(base, scale=100, digits=0, unit='%')} → {fmt_value(lora, scale=100, digits=0, unit='%')}"
    if _point(diff) is None:
        return cell
    cell += f" ({fmt_ci(diff, scale=100, digits=0, unit=' pts', sign=True)})"
    if isinstance(diff, dict) and diff.get("significant") is False:
        cell += ", CI includes 0"
    return cell


def fmt_bool(value: Any, *, yes: str = "yes", no: str = "no") -> str:
    if value is None:
        return MISSING
    return yes if value else no


# --------------------------------------------------------------------------- #
# Acceptance targets (docs/01 §B)


@dataclass(frozen=True)
class Verdict:
    target: str
    claim: str
    status: str          # met | missed | unmeasured
    detail: str
    source: str

    SYMBOLS: ClassVar[dict[str, str]] = {"met": "met", "missed": "MISSED", "unmeasured": "not measured"}

    @property
    def symbol(self) -> str:
        return self.SYMBOLS[self.status]


@dataclass(frozen=True)
class Target:
    id: str
    claim: str
    source: str
    check: Callable[[Results, Sequence[str]], tuple[str, str]]

    def verdict(self, results: Results, brands: Sequence[str]) -> Verdict:
        status, detail = self.check(results, brands)
        return Verdict(self.id, self.claim, status, detail, self.source)


def _judge(parts: dict[str, Any], ok: Callable[[Any], bool], render: Callable[[Any], str]) -> tuple[str, str]:
    """Met only when every part is present *and* passes. Missing beats guessing."""
    if not parts or any(v is None for v in parts.values()):
        have = {k: v for k, v in parts.items() if v is not None}
        detail = ", ".join(f"{k}: {render(v)}" for k, v in have.items()) if have else MISSING
        return "unmeasured", detail
    detail = ", ".join(f"{k}: {render(v)}" for k, v in parts.items())
    return ("met" if all(ok(v) for v in parts.values()) else "missed"), detail


def _per_brand(path: str, *, ok, render):
    def check(results: Results, brands: Sequence[str]) -> tuple[str, str]:
        stem, _, rest = path.partition(".")
        parts = {b: results.get(f"{stem}_{b}.{rest}") for b in brands}
        return _judge(parts, ok, render)

    return check


def _single(path: str, *, label: str, ok, render):
    def check(results: Results, brands: Sequence[str]) -> tuple[str, str]:
        return _judge({label: results.get(path)}, ok, render)

    return check


def _b1(results: Results, brands: Sequence[str]) -> tuple[str, str]:
    """>= 20 points *and* a CI that excludes 0 -- both, per brand."""
    parts = {b: results.get(f"lora_vs_base_{b}.pass_diff") for b in brands}
    return _judge(
        parts,
        ok=lambda d: _point(d) is not None and _point(d) >= 0.20 and bool(d.get("significant")),
        render=lambda d: fmt_ci(d, scale=100, digits=0, unit=" pts", sign=True)
        + ("" if d.get("significant") else " (CI includes 0)"),
    )


def _b5(results: Results, brands: Sequence[str]) -> tuple[str, str]:
    """The target is *reported with a CI*, not a value -- so check the interval."""
    parts = {b: results.get(f"loop_{b}.gpu_s_per_accepted") for b in brands}
    return _judge(
        parts,
        ok=lambda d: isinstance(d, dict) and {"low", "high"} <= set(d),
        render=lambda d: fmt_ci(d, digits=1, unit=" GPU-s"),
    )


def _b7(results: Results, brands: Sequence[str]) -> tuple[str, str]:
    speedup = results.get("fast_path.speedup_b1")
    drop = results.get("fast_path.pass_drop_points")
    parts: dict[str, Any] = {"speedup (batch 1)": speedup, "pass drop": drop}
    if speedup is None or drop is None:
        return _judge(parts, ok=lambda v: True, render=lambda v: fmt_value(v, digits=1))
    status = "met" if (speedup >= 3.0 and drop <= 8.0) else "missed"
    brand = results.get("fast_path.brand")
    suffix = f", timed on brand {brand}" if brand else ""
    # `pass_drop_points` is positive when the fast path passes *less* often, so it
    # is negated for display: a reader scanning a Δ column reads + as better.
    return status, f"{speedup:.1f}× faster, pass rate {-drop:+.1f} points{suffix}"


TARGETS: tuple[Target, ...] = (
    Target("B1", "LoRA raises the brand pass rate by ≥ 20 points over base, CI excludes 0",
           "lora_vs_base_<brand>", _b1),
    Target("B2", "Prompt alignment preserved: mean CLIPScore within 3% of base",
           "lora_vs_base_<brand>",
           _per_brand("lora_vs_base.clip_ratio_drop_pct",
                      ok=lambda v: _point(v) is not None and _point(v) <= 3.0,
                      render=lambda v: fmt_value(v, digits=1, unit="%"))),
    Target("B3", "Evaluator vs mean human rating: Spearman ≥ 0.5 on the heldout half",
           "evaluator_agreement",
           _single("evaluator_agreement.spearman_heldout", label="ρ",
                   ok=lambda v: _point(v) is not None and _point(v) >= 0.5,
                   render=lambda v: fmt_ci(v, digits=2))),
    Target("B4", "The loop accepts ≥ 85% of requests within 3 attempts", "loop_<brand>",
           _per_brand("loop.accept_within_3",
                      ok=lambda v: _point(v) is not None and _point(v) >= 0.85,
                      render=lambda v: fmt_ci(v, scale=100, digits=0, unit="%"))),
    Target("B5", "GPU-seconds per accepted image reported, with a CI", "loop_<brand>", _b5),
    Target("B6", "Humans rate ≥ 80% of loop-accepted images publishable", "spotcheck",
           _single("spotcheck.publishable", label="publishable",
                   ok=lambda v: _point(v) is not None and _point(v) >= 0.80,
                   render=lambda v: fmt_ci(v, scale=100, digits=0, unit="%"))),
    Target("B7", "4-step LCM path ≥ 3× faster per image, pass-rate drop ≤ 8 points",
           "fast_path", _b7),
    Target("B8", "Cross-brand leakage ≤ 10%", "leakage",
           _single("leakage.leakage_macro", label="leakage",
                   ok=lambda v: _point(v) is not None and _point(v) <= 0.10,
                   render=lambda v: fmt_value(v, scale=100, digits=1, unit="%"))),
    Target("B9", "100% of delivered images carry a C2PA manifest that reads back", "c2pa",
           _single("c2pa.coverage", label="coverage",
                   ok=lambda v: _point(v) is not None and _point(v) >= 1.0,
                   render=lambda v: fmt_value(v, scale=100, digits=0, unit="%"))),
)


def evaluate_targets(results: Results, brands: Sequence[str]) -> list[Verdict]:
    return [t.verdict(results, brands) for t in TARGETS]


def target_summary(verdicts: Sequence[Verdict]) -> dict[str, int]:
    counts = {"met": 0, "missed": 0, "unmeasured": 0}
    for v in verdicts:
        counts[v.status] += 1
    return counts


# --------------------------------------------------------------------------- #
# Tables


def _row(cells: Iterable[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def readme_table(results: Results, brands: Sequence[str]) -> list[str]:
    """The docs/04 §6 table, one row per brand."""
    header = [
        "Brand", "Pass rate base → LoRA (Δ, 95% CI)", "CLIPScore ratio", "Loop accept ≤3",
        "GPU-s / accepted", "Human publishable (accepted)", "LCM speedup / Δpass", "Leakage",
    ]
    lines = [_row(header), _row(["---"] * len(header))]
    fast_brand = results.get("fast_path.brand")
    for brand in brands:
        lora = f"lora_vs_base_{brand}"
        loop = f"loop_{brand}"
        if fast_brand is None:
            lcm = MISSING
        elif brand == fast_brand:
            drop = results.get("fast_path.pass_drop_points")
            lcm = (
                f"{fmt_value(results.get('fast_path.speedup_b1'), digits=1, unit='×')} / "
                f"{fmt_value(None if drop is None else -drop, digits=1, unit=' pts', sign=True)}"
            )
        else:
            lcm = f"not timed (benchmarked on {fast_brand})"
        lines.append(_row([
            brand.upper(),
            fmt_pass_arrow(results.get(f"{lora}.pass_base"), results.get(f"{lora}.pass_lora"),
                           results.get(f"{lora}.pass_diff")),
            fmt_ci(results.get(f"{lora}.clip_ratio"), digits=3),
            fmt_ci(results.get(f"{loop}.accept_within_3"), scale=100, digits=0, unit="%"),
            fmt_ci(results.get(f"{loop}.gpu_s_per_accepted"), digits=1),
            fmt_ci(results.get(f"spotcheck.publishable_{brand}"), scale=100, digits=0, unit="%"),
            lcm,
            fmt_value(results.get(f"leakage.leakage_{brand}"), scale=100, digits=1, unit="%"),
        ]))
    lines += [
        "",
        (f"Evaluator agreement: Spearman ρ = {fmt_ci(results.get('evaluator_agreement.spearman_heldout'), digits=2)} "
        f"on the heldout half (n = {results.get('evaluator_agreement.n_heldout', MISSING)}), "
        f"AUROC = {fmt_value(results.get('evaluator_agreement.auroc_heldout'), digits=2)}, "
        f"inter-rater α = {fmt_value(results.get('evaluator_agreement.krippendorff_alpha'), digits=2)}."),
    ]
    return lines


def targets_table(verdicts: Sequence[Verdict]) -> list[str]:
    header = ["Target", "Claim", "Verdict", "Measured"]
    lines = [_row(header), _row(["---"] * len(header))]
    for v in verdicts:
        lines.append(_row([v.target, v.claim, v.symbol, v.detail]))
    return lines


def missing_report(results: Results, brands: Sequence[str]) -> list[tuple[str, str]]:
    """(result file, command) for every result the report wanted and did not find."""
    wanted: list[str] = ["kit_stats", "evaluator_agreement", "lora_vs_base_macro", "loop_macro",
                         "spotcheck", "fast_path", "leakage", "c2pa", "neardup"]
    for brand in brands:
        wanted += [f"lora_vs_base_{brand}", f"loop_{brand}"]
    have = set(results.names)
    return [(name, produced_by(name)) for name in sorted(set(wanted)) if name not in have]


# --------------------------------------------------------------------------- #
# README injection


BEGIN_MARKER = "<!-- BEGIN GENERATED: results -->"
END_MARKER = "<!-- END GENERATED: results -->"


def results_section(results: Results, brands: Sequence[str]) -> list[str]:
    """The block `make report` writes into README.md between the markers."""
    verdicts = evaluate_targets(results, brands)
    counts = target_summary(verdicts)
    lines = [
        BEGIN_MARKER,
        "<!-- Written by `make report` from results/*.json. Do not edit by hand (hard rule 6). -->",
        "",
        "## Results",
        "",
    ]
    missing = missing_report(results, brands)
    if not results.names:
        lines += [
            "**No experiment has been run yet**, so there is nothing here to report. The table",
            "below is the shape of the answer, not an answer. Every cell is filled by",
            "`make report` from `results/*.json` once the runs exist; see *Reproducing it* in",
            "[WRITEUP.md](WRITEUP.md) for the order.",
            "",
        ]
    else:
        lines += [
            (f"Acceptance targets ([docs/01](docs/01_PROJECT_PLAN.md) §B): "
            f"**{counts['met']} met, {counts['missed']} missed, {counts['unmeasured']} not measured.**"),
            "",
        ]
    lines += readme_table(results, brands)
    lines += ["", "### Acceptance targets", ""]
    lines += targets_table(verdicts)
    if missing:
        lines += ["", "### Not measured yet", "", "| Result | Produced by |", "|---|---|"]
        lines += [_row([f"`results/{name}.json`", f"`{command}`"]) for name, command in missing]
    for warning in results.consistency_warnings():
        lines += ["", f"> **Caveat:** {warning}."]
    lines += ["", END_MARKER]
    return lines


def inject(text: str, block: str) -> str:
    """Replace the marked region of README.md, or append it if absent."""
    start = text.find(BEGIN_MARKER)
    end = text.find(END_MARKER)
    if start == -1 or end == -1:
        separator = "" if text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
        return text + separator + block + "\n"
    if end < start:
        raise ValueError("README markers are in the wrong order")
    return text[:start] + block + text[end + len(END_MARKER):]


def update_readme(
    results: Results,
    brands: Sequence[str],
    readme_path: Path = Path("README.md"),
) -> Path:
    readme_path = Path(readme_path)
    block = "\n".join(results_section(results, brands))
    readme_path.write_text(inject(readme_path.read_text(), block))
    return readme_path
