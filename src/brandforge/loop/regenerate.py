"""The verify-and-regenerate loop and its cost accounting (T09, docs/02 §3.7).

Run **by round, not by request**: every pending request is generated, then the
whole round is scored in one pass, then the failures are fixed for the next
round. The per-request pseudocode in the design describes the same policy --
each attempt depends only on its own previous failure -- but a GPU that batches
four images at a time and an evaluator that loads SigLIP once would both be
wasted on a request-at-a-time loop.

Each round lands in its own directory (`attempt1/`, `attempt2/`, ...) so that
scoring a round sees only that round's images, and so a crash leaves a complete
record of everything before it. `attempts.jsonl` is appended after each round
and is the authoritative log: replaying it rebuilds exactly where the loop was,
which is what `--resume` does.

Cost per accepted image is Σ (generation + evaluation) seconds over *all*
attempts of *all* requests, divided by the number accepted (docs/04 §2) --
including the seconds spent on requests that were never accepted, because those
are part of what an accepted image costs.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import pandas as pd

from brandforge.common.manifest import write_result
from brandforge.common.sidecar import Sidecar
from brandforge.common.stats import ratio_bootstrap_ci, wilson_ci
from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, BrandKit, load_config, load_kit
from brandforge.data.prompts import OUT_DIR as PROMPTS_DIR
from brandforge.data.prompts import prompt_for_mode, read_jsonl
from brandforge.eval.composite import EvaluatorParams
from brandforge.eval.run import apply_params
from brandforge.gen.pipeline import SdxlGenerator, SynchronizedTimer, cuda_sync, image_name, write_results
from brandforge.loop.policy import MAX_ATTEMPTS, RequestState, apply_fixes, fail_reasons

LOOP_DIR = Path("runs/loop")
RESULTS_DIR = Path("results")
ATTEMPTS_LOG = "attempts.jsonl"
ACCEPTED_DIR = "accepted"
N_BOOTSTRAP = 10_000

Scorer = Callable[[Path], pd.DataFrame]


@dataclass(frozen=True)
class AttemptRecord:
    """One generated-and-judged image, as written to `attempts.jsonl`."""

    prompt_id: str
    brand: str
    attempt: int
    seed: int
    adapter_weight: float
    prompt: str
    prompt_extra: str
    prompt_sent: str
    negative_prompt: str
    image: str
    gpu_s: float
    eval_s: float
    palette: float
    style: float
    clipscore: float
    clipscore_norm: float
    composite: float
    text_ok: bool
    safe_ok: bool
    passed: bool
    fail_reasons: list[str] = field(default_factory=list)
    next_fix: str = ""

    @property
    def seconds(self) -> float:
        return float(self.gpu_s) + float(self.eval_s)


def describe_fix(before: RequestState, after: RequestState, reasons: Sequence[str]) -> str:
    """A line a human can read in the log and recognise as the right move."""
    if not reasons:
        return ""
    changes = [f"seed -> {after.seed}"] if after.attempt <= len(after.seeds) else ["out of seeds"]
    if after.prompt_extra != before.prompt_extra:
        changes.append("appended palette words")
    if after.negative_prompt != before.negative_prompt:
        changes.append("strengthened negative prompt")
    if after.adapter_weight != before.adapter_weight:
        changes.append(f"LoRA weight {before.adapter_weight} -> {after.adapter_weight}")
    return f"{'+'.join(reasons)}: " + ", ".join(changes)


# --------------------------------------------------------------------------- #
# state


def initial_states(records: Sequence[dict], brand: str, weight: float) -> dict[str, RequestState]:
    return {
        r["id"]: RequestState(
            prompt_id=r["id"],
            brand=brand,
            prompt=r["prompt"],
            trigger=r["trigger"],
            negative_prompt=r["negative_prompt"],
            seeds=tuple(int(s) for s in r["seeds"]),
            adapter_weight=weight,
        )
        for r in records
    }


def read_log(path: Path) -> list[AttemptRecord]:
    path = Path(path)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [AttemptRecord(**row) for row in rows]


def append_log(path: Path, records: Sequence[AttemptRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def replay(
    log: Sequence[AttemptRecord],
    states: dict[str, RequestState],
    kit: BrandKit,
    *,
    style_step: float,
    style_max: float,
) -> tuple[dict[str, RequestState], dict[str, AttemptRecord]]:
    """Rebuild where the loop was from its log: pending states, accepted, round.

    The fixes are deterministic in (state, reasons), so re-applying them to the
    logged state reproduces the next attempt exactly. That is why `--resume`
    cannot quietly diverge from an uninterrupted run.
    """
    latest: dict[str, AttemptRecord] = {}
    for record in log:
        if record.attempt >= latest.get(record.prompt_id, record).attempt:
            latest[record.prompt_id] = record

    accepted: dict[str, AttemptRecord] = {}
    pending: dict[str, RequestState] = dict(states)
    for prompt_id, record in latest.items():
        if prompt_id not in pending:
            continue
        if record.passed:
            accepted[prompt_id] = record
            pending.pop(prompt_id)
            continue
        state = RequestState(
            prompt_id=prompt_id,
            brand=record.brand,
            prompt=record.prompt,
            trigger=pending[prompt_id].trigger,
            negative_prompt=record.negative_prompt,
            seeds=pending[prompt_id].seeds,
            prompt_extra=record.prompt_extra,
            adapter_weight=record.adapter_weight,
            attempt=record.attempt,
        )
        pending[prompt_id] = apply_fixes(
            state, record.fail_reasons, kit, style_step=style_step, style_max=style_max
        )
    return pending, accepted


# --------------------------------------------------------------------------- #
# one round


def generate_round(
    generator: SdxlGenerator,
    states: Sequence[RequestState],
    brand: str,
    out_dir: Path,
    attempt: int,
    *,
    mode: str = "lora",
    overwrite: bool = False,
) -> None:
    """Generate every pending request for one round, grouped by LoRA weight.

    Grouping matters: `set_adapters` is a pipeline-wide switch, so requests that
    the style fix pushed to a higher weight have to be generated together rather
    than silently inheriting whichever weight ran last.
    """
    out_dir = Path(out_dir)
    by_weight: dict[float, list[RequestState]] = {}
    for state in states:
        if not overwrite and (out_dir / image_name(state.prompt_id, attempt)).exists():
            continue
        by_weight.setdefault(state.adapter_weight, []).append(state)

    for weight in sorted(by_weight):
        group = by_weight[weight]
        results = generator.generate(
            [s.as_record() for s in group],
            brand=brand,
            mode=mode,
            seed_index=attempt - 1,
            attempt=attempt,
            adapter_weight=weight,
        )
        write_results(results, out_dir)
        print(f"  attempt {attempt}: {len(results)} images at LoRA weight {weight}")


def judge_round(
    scorer: Scorer,
    out_dir: Path,
    states: dict[str, RequestState],
    params: EvaluatorParams,
    kit: BrandKit,
    attempt: int,
    *,
    style_step: float,
    style_max: float,
    max_attempts: int = MAX_ATTEMPTS,
    sync: Callable[[], None] = cuda_sync,
    clock: Callable[[], float] | None = None,
) -> tuple[list[AttemptRecord], dict[str, RequestState], dict[str, AttemptRecord]]:
    """Score one round, decide each request, and fix the failures."""
    import time

    with SynchronizedTimer(sync, clock or time.perf_counter) as timer:
        frame = apply_params(scorer(Path(out_dir)), params)
    eval_s = float(timer.seconds) / max(len(frame), 1)

    records, still_pending, accepted = [], {}, {}
    for row in frame.to_dict("records"):
        state = states.get(row["prompt_id"])
        if state is None:
            # A leftover from a run with a different --limit; it is not part of
            # this run's requests and must not be judged into its numbers.
            print(f"  note: {row['image']} is not a pending request this round; skipped")
            continue
        if row["passed"] is None:
            raise ValueError(
                f"{row['prompt_id']} came back undecided: the evaluator had no frozen "
                "threshold. Run `make calibrate` before the loop (docs/04 §5)."
            )
        reasons = [] if row["passed"] else fail_reasons(row, params)
        # On the last attempt there is no next one to fix: the request is
        # flagged and delivers its best attempt (docs/02 §3.7).
        last = attempt >= max_attempts
        nxt = (
            apply_fixes(state, reasons, kit, style_step=style_step, style_max=style_max)
            if reasons and not last
            else state
        )
        if reasons and not last and not nxt.differs_from(state):
            raise ValueError(
                f"{state.prompt_id} attempt {attempt + 1} would repeat attempt {attempt} "
                f"exactly (reasons {reasons}). A retry that changes nothing burns GPU time "
                "for an identical image."
            )
        record = AttemptRecord(
            prompt_id=state.prompt_id,
            brand=state.brand,
            attempt=attempt,
            seed=state.seed,
            adapter_weight=state.adapter_weight,
            prompt=state.prompt,
            prompt_extra=state.prompt_extra,
            prompt_sent=prompt_for_mode(state.as_record(), "lora"),
            negative_prompt=state.negative_prompt,
            image=str(Path(out_dir) / row["image"]),
            gpu_s=float(row["gpu_s"]),
            eval_s=eval_s,
            palette=float(row["palette"]),
            style=float(row["style"]),
            clipscore=float(row["clipscore"]),
            clipscore_norm=float(row["clipscore_norm"]),
            composite=float(row["composite"]),
            text_ok=bool(row["text_ok"]),
            safe_ok=bool(row["safe_ok"]),
            passed=bool(row["passed"]),
            fail_reasons=reasons,
            next_fix=(
                ""
                if not reasons
                else f"{'+'.join(reasons)}: no attempts left, flagged for review"
                if last
                else describe_fix(state, nxt, reasons)
            ),
        )
        records.append(record)
        if record.passed:
            accepted[state.prompt_id] = record
        else:
            still_pending[state.prompt_id] = nxt
    return records, still_pending, accepted


# --------------------------------------------------------------------------- #
# the loop


@dataclass
class LoopOutcome:
    brand: str
    out_dir: Path
    log: list[AttemptRecord]
    accepted: dict[str, AttemptRecord]
    flagged: dict[str, AttemptRecord]      # best attempt of each request never accepted

    @property
    def n_requests(self) -> int:
        return len(self.accepted) + len(self.flagged)


def best_attempt(log: Sequence[AttemptRecord], prompt_id: str) -> AttemptRecord:
    """The highest-scoring attempt, which is what a flagged request delivers."""
    tries = [r for r in log if r.prompt_id == prompt_id]
    return max(tries, key=lambda r: (r.text_ok and r.safe_ok, r.composite))


def link_accepted(accepted: dict[str, AttemptRecord], out_dir: Path) -> Path:
    """Gather the accepted images under one directory, for T11 and `make sign`.

    The image is linked; the sidecar is **rewritten** rather than linked,
    because a sidecar names the file it describes. An image accepted on attempt
    two is `test_a_0000_a2.png` in `attempt2/` and `test_a_0000.png` here, and a
    copied sidecar would point at a file that does not exist in this directory
    -- which `read_set()` is entitled to assume it does.
    """
    target = Path(out_dir) / ACCEPTED_DIR
    target.mkdir(parents=True, exist_ok=True)
    for record in accepted.values():
        source = Path(record.image).resolve()
        if not source.exists():
            continue
        delivered = f"{record.prompt_id}.png"
        link = target / delivered
        if not link.exists():
            try:
                link.symlink_to(source)
            except OSError:  # pragma: no cover - platform dependent
                link.write_bytes(source.read_bytes())
        sidecar = source.with_suffix(".json")
        if sidecar.exists():
            replace(Sidecar.read(sidecar), image=delivered).write(target)
    return target


def run_brand(
    brand: str,
    prompts_path: Path,
    out_dir: Path,
    *,
    params: EvaluatorParams,
    scorer: Scorer,
    generator: SdxlGenerator,
    kit: BrandKit,
    config: dict | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    limit: int | None = None,
    resume: bool = True,
    mode: str = "lora",
    sync: Callable[[], None] = cuda_sync,
    clock: Callable[[], float] | None = None,
) -> LoopOutcome:
    """Up to `max_attempts` rounds over every test prompt for one brand.

    `mode` exists for the service (docs/02 §3.11), which runs one request
    through this same function rather than reimplementing the policy: a request
    may ask for the fast path. The batch loop always uses `lora`, because G3 is
    defined against G1.
    """
    config = config or {}
    loop_cfg = config.get("loop") or {}
    style_step = float(loop_cfg.get("style_weight_step", 0.1))
    style_max = float(loop_cfg.get("style_weight_max", 1.2))
    weight = float(
        (((config.get("generation") or {}).get("modes") or {}).get("lora") or {})
        .get("adapter_weight", 1.0)
    )

    records = read_jsonl(Path(prompts_path))
    if limit:
        records = records[:limit]
    for record in records:
        if len(record["seeds"]) < max_attempts:
            raise ValueError(
                f"prompt {record['id']} has {len(record['seeds'])} seeds but the loop runs "
                f"{max_attempts} attempts; every attempt needs its own seed. Raise "
                "prompts.seeds_per_prompt in configs/default.yaml and re-run `make prompts`."
            )

    out_dir = Path(out_dir)
    log_path = out_dir / ATTEMPTS_LOG
    states = initial_states(records, brand, weight)
    log = list(read_log(log_path)) if resume else []
    if log:
        print(f"resuming {brand} from {len(log)} logged attempt(s)")
    pending, accepted = replay(log, states, kit, style_step=style_step, style_max=style_max)

    for attempt in range(1, max_attempts + 1):
        round_states = {pid: s for pid, s in pending.items() if s.attempt == attempt}
        if not round_states:
            continue
        generate_round(generator, list(round_states.values()), brand,
                       out_dir / f"attempt{attempt}", attempt, mode=mode)
        new_records, still_pending, newly_accepted = judge_round(
            scorer, out_dir / f"attempt{attempt}", round_states, params, kit, attempt,
            style_step=style_step, style_max=style_max, max_attempts=max_attempts,
            sync=sync, clock=clock,
        )
        append_log(log_path, new_records)
        log += new_records
        accepted.update(newly_accepted)
        pending = {pid: s for pid, s in pending.items() if pid not in round_states}
        pending.update(still_pending)
        print(
            f"  attempt {attempt}: {len(newly_accepted)} accepted, "
            f"{len(still_pending)} still pending"
        )

    flagged = {pid: best_attempt(log, pid) for pid in pending}
    link_accepted(accepted, out_dir)
    return LoopOutcome(brand, out_dir, log, accepted, flagged)


# --------------------------------------------------------------------------- #
# metrics


def loop_metrics(
    outcome: LoopOutcome,
    *,
    gpu_usd_per_hour: float | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    seed: int = 0,
    n_resamples: int = N_BOOTSTRAP,
) -> dict:
    """Acceptance by attempt, cost per accepted image, and why things failed."""
    n = outcome.n_requests
    if n == 0:
        raise ValueError("the loop ran no requests")

    per_request_seconds: dict[str, float] = {}
    accepted_at: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    for record in outcome.log:
        per_request_seconds[record.prompt_id] = (
            per_request_seconds.get(record.prompt_id, 0.0) + record.seconds
        )
        if record.passed:
            accepted_at[record.prompt_id] = record.attempt
        for reason in record.fail_reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    ids = sorted(per_request_seconds)
    seconds = [per_request_seconds[i] for i in ids]
    was_accepted = [1.0 if i in accepted_at else 0.0 for i in ids]

    metrics: dict = {
        "n_requests": n,
        "n_accepted": len(outcome.accepted),
        "n_flagged": len(outcome.flagged),
        "n_attempts": len(outcome.log),
        "accept_within_3": wilson_ci(len(outcome.accepted), n),
        "attempts_per_accepted": (
            float(len(outcome.log) / len(outcome.accepted)) if outcome.accepted else None
        ),
        "fail_reason_counts": dict(sorted(reason_counts.items())),
        "gen_s_total": float(sum(r.gpu_s for r in outcome.log)),
        "eval_s_total": float(sum(r.eval_s for r in outcome.log)),
        "gpu_s_total": float(sum(r.seconds for r in outcome.log)),
    }
    for attempt in range(1, max_attempts + 1):
        hits = sum(1 for a in accepted_at.values() if a == attempt)
        metrics[f"accept_attempt_{attempt}"] = wilson_ci(hits, n)

    if outcome.accepted:
        metrics["gpu_s_per_accepted"] = ratio_bootstrap_ci(
            seconds, was_accepted, n_resamples=n_resamples, seed=seed
        )
        metrics["usd_per_accepted"] = (
            float(metrics["gpu_s_per_accepted"]["point"] * gpu_usd_per_hour / 3600.0)
            if gpu_usd_per_hour
            else None
        )
    else:
        metrics["gpu_s_per_accepted"] = None
        metrics["usd_per_accepted"] = None
    metrics["gpu_usd_per_hour"] = gpu_usd_per_hour
    return metrics


def macro_metrics(
    outcomes: Sequence[LoopOutcome],
    *,
    gpu_usd_per_hour: float | None = None,
    seed: int = 0,
    n_resamples: int = N_BOOTSTRAP,
) -> dict:
    """Both brands' requests pooled (docs/07 reads `accept_within_3`, `gpu_s_per_accepted`)."""
    n = sum(o.n_requests for o in outcomes)
    n_accepted = sum(len(o.accepted) for o in outcomes)
    seconds, was_accepted = [], []
    for outcome in outcomes:
        per_request: dict[str, float] = {}
        for record in outcome.log:
            per_request[record.prompt_id] = per_request.get(record.prompt_id, 0.0) + record.seconds
        for prompt_id in sorted(per_request):
            seconds.append(per_request[prompt_id])
            was_accepted.append(1.0 if prompt_id in outcome.accepted else 0.0)

    ratio = (
        ratio_bootstrap_ci(seconds, was_accepted, n_resamples=n_resamples, seed=seed)
        if n_accepted
        else None
    )
    return {
        "brands": sorted(o.brand for o in outcomes),
        "n_requests": n,
        "n_accepted": n_accepted,
        "accept_within_3": wilson_ci(n_accepted, n),
        "gpu_s_per_accepted": ratio,
        "usd_per_accepted": (
            float(ratio["point"] * gpu_usd_per_hour / 3600.0) if ratio and gpu_usd_per_hour else None
        ),
        "gpu_usd_per_hour": gpu_usd_per_hour,
    }


# --------------------------------------------------------------------------- #
# CLI


def default_scorer(brands_dir: Path, config: dict, params: EvaluatorParams) -> Scorer:
    from brandforge.eval.run import score_set

    def scorer(set_dir: Path) -> pd.DataFrame:
        return score_set(set_dir, brands_dir=brands_dir, config=config, params=params)

    return scorer


def show_log(path: Path, n: int = 10) -> str:
    """A readable sample of attempt logs -- T09's done-check reads this."""
    records = read_log(path)[:n]
    lines = []
    for r in records:
        verdict = "ACCEPT" if r.passed else "retry "
        lines.append(
            f"{verdict} {r.prompt_id} a{r.attempt} seed={r.seed} w={r.adapter_weight} "
            f"score={r.composite:+.3f} palette={r.palette:.2f} style={r.style:.2f} "
            f"clip={r.clipscore:.1f}"
        )
        lines.append(f"        sent: {r.prompt_sent}")
        if r.fail_reasons:
            lines.append(f"        fix : {r.next_fix}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify-and-regenerate loop (docs/02 §3.7).")
    parser.add_argument("--brand")
    parser.add_argument("--all-brands", action="store_true")
    parser.add_argument("--limit", type=int, help="first N prompts only, for a smoke test")
    parser.add_argument("--no-resume", action="store_true", help="ignore an existing attempts log")
    parser.add_argument("--show", type=int, metavar="N",
                        help="print the first N attempt logs for a brand and exit")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    parser.add_argument("--loop-dir", type=Path, default=LOOP_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        brands = list(config.get("brands") or []) if args.all_brands else [args.brand]
        if not brands or brands == [None]:
            parser.error("pass --brand <id> or --all-brands")

        if args.show:
            for brand in brands:
                print(f"--- {brand} ---")
                print(show_log(args.loop_dir / f"test_{brand}" / ATTEMPTS_LOG, args.show))
            return 0

        params = EvaluatorParams.load(
            Path((config.get("evaluator") or {}).get("params_file", "results/evaluator_params.json"))
        )
        price = config.get("gpu_usd_per_hour")
        max_attempts = int((config.get("loop") or {}).get("max_attempts", MAX_ATTEMPTS))

        generator = SdxlGenerator(config=config, brands_dir=args.brands_dir)
        generator.load_adapters(brands, with_lcm=False)

        outcomes = []
        for brand in brands:
            print(f"loop: brand {brand}")
            outcome = run_brand(
                brand,
                args.prompts_dir / f"test_{brand}.jsonl",
                args.loop_dir / f"test_{brand}",
                params=params,
                scorer=default_scorer(args.brands_dir, config, params),
                generator=generator,
                kit=load_kit(brand, args.brands_dir),
                config=config,
                max_attempts=max_attempts,
                limit=args.limit,
                resume=not args.no_resume,
            )
            outcomes.append(outcome)
            path = write_result(
                f"loop_{brand}",
                loop_metrics(outcome, gpu_usd_per_hour=price, max_attempts=max_attempts,
                             seed=args.seed, n_resamples=args.resamples),
                config,
                args.results_dir,
            )
            print(f"wrote {path}")

        path = write_result(
            "loop_macro",
            macro_metrics(outcomes, gpu_usd_per_hour=price, seed=args.seed,
                          n_resamples=args.resamples),
            config,
            args.results_dir,
        )
        print(f"wrote {path}")
        if price is None:
            print(
                "note: gpu_usd_per_hour is null in the config, so $ per accepted image is "
                "null. Set what you actually pay and re-run (`make check-data` enforces it)."
            )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
