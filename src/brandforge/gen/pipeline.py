"""SDXL generation with per-brand LoRA adapters (docs/02 §3.4, docs/06 §2).

One pipeline is built once and reused: SDXL fp16 with the fp16-fix VAE, every
brand's LoRA loaded as a named adapter (`brand_a`, `brand_b`) and LCM-LoRA as
`lcm`. A mode then selects adapters, scheduler and sampler settings, which is
what makes base, LoRA and LCM comparable on one GPU without reloading weights.

**Matched comparisons (hard rule 5).** Prompts and seeds come from the committed
`prompts/*.jsonl`, never from here. Every mode reads the same `seeds[seed_index]`
for the same prompt id, so a base-vs-LoRA difference cannot be a seed difference.
The one intended asymmetry is the trigger, which `data.prompts.prompt_for_mode`
adds for LoRA modes and withholds from base.

**Timing (hard rule 7).** CUDA is asynchronous: without a synchronize the clock
reads when the work was *queued*, not when it finished, and the first batch
absorbs the cost of every later one. `SynchronizedTimer` syncs before starting
the clock and again before stopping it. Per-image GPU seconds are the batch time
divided by the batch size, so B5's cost per accepted image is built on measured
work rather than wall clock.

The pipeline object is injectable so batching, mode selection, seeding, timing
and sidecar writing are all testable without a GPU or 7 GB of weights.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from brandforge.common.sidecar import MODES, Sidecar
from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, load_config, load_kit
from brandforge.data.prompts import OUT_DIR as PROMPTS_DIR
from brandforge.data.prompts import prompt_for_mode, read_jsonl

GEN_DIR = Path("runs/gen")
LORA_DIR = Path("runs")
LCM_ADAPTER = "lcm"
SELECTED_FILE = "selected.json"
LCM_REPO = "latent-consistency/lcm-lora-sdxl"

DEFAULT_MODE_SETTINGS = {
    "base": {"steps": 30, "cfg": 6.0},
    "lora": {"steps": 30, "cfg": 6.0, "adapter_weight": 1.0},
    "lora_lcm": {"steps": 4, "cfg": 1.5, "adapter_weight": 1.0},
}


# --------------------------------------------------------------------------- #
# modes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModeSettings:
    """Everything a mode changes about a generation call."""

    mode: str
    steps: int
    cfg: float
    adapters: tuple[tuple[str, float], ...]  # (adapter_name, weight)
    scheduler: str                            # "default" | "lcm"

    @property
    def adapter_weights(self) -> dict[str, float]:
        return dict(self.adapters)

    @property
    def uses_lora(self) -> bool:
        return bool(self.adapters)


def mode_settings(
    mode: str,
    brand: str,
    config: dict | None = None,
    *,
    adapter_weight: float | None = None,
    cfg: float | None = None,
    adapter_name: str | None = None,
) -> ModeSettings:
    """Resolve a mode against `configs/default.yaml -> generation.modes`.

    `adapter_weight` overrides the configured brand-LoRA weight for one call;
    the regenerate loop raises it after a style failure (docs/02 §3.7). The LCM
    adapter is never scaled with it -- that one is a sampler, not a style.

    `cfg` overrides the guidance scale for one call, which is what the fast-path
    sweep varies over {1.0, 1.5, 2.0} on val prompts (docs/02 §3.8).

    `adapter_name` overrides which loaded adapter the brand slot uses, so one
    pipeline can generate with several LoRAs for the *same* brand. Checkpoint
    selection (T06) needs exactly that: `brand` still picks the kit, the
    negative prompt and the trigger, while the weights come from one checkpoint
    at a time.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    configured = ((config or {}).get("generation") or {}).get("modes") or {}
    settings = {**DEFAULT_MODE_SETTINGS[mode], **(configured.get(mode) or {})}
    weight = float(settings.get("adapter_weight", 1.0) if adapter_weight is None else adapter_weight)
    guidance = float(settings["cfg"] if cfg is None else cfg)

    slot = adapter_name or f"brand_{brand}"
    if mode == "base":
        adapters: tuple[tuple[str, float], ...] = ()
        scheduler = "default"
    elif mode == "lora":
        adapters = ((slot, weight),)
        scheduler = "default"
    else:
        adapters = ((slot, weight), (LCM_ADAPTER, 1.0))
        scheduler = "lcm"
    return ModeSettings(mode, int(settings["steps"]), guidance, adapters, scheduler)


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #
class SynchronizedTimer:
    """Times a region with a device sync on each side (hard rule 7).

    `sync` and `clock` are injected so a test can assert the ordering -- that the
    clock is never read with work still queued -- without a CUDA device.
    """

    def __init__(self, sync: Callable[[], None], clock: Callable[[], float] = time.perf_counter) -> None:
        self._sync = sync
        self._clock = clock
        self.seconds: float | None = None

    def __enter__(self) -> Self:
        self._sync()
        self._start = self._clock()
        return self

    def __exit__(self, *exc: object) -> None:
        self._sync()
        self.seconds = self._clock() - self._start


def default_lcm_scheduler(scheduler_config: Any) -> Any:
    """Build an LCMScheduler from the pipeline's default scheduler config.

    Injectable on `SdxlGenerator`, and deliberately not forgiving: LCM-LoRA at 4
    steps on the default scheduler produces noise, so a missing diffusers must
    raise here rather than let `lora_lcm` quietly run with the wrong sampler.
    """
    from diffusers import LCMScheduler

    return LCMScheduler.from_config(scheduler_config)


def resolve_lora_path(brand: str, lora_dir: Path = LORA_DIR) -> Path:
    """Where brand `brand`'s LoRA weights actually live.

    `runs/lora_<brand>/` holds the final-step weights. When `make select` (T06)
    has run and picked an earlier checkpoint, it leaves `selected.json` there
    naming that checkpoint, and everything downstream must load *that* -- the
    whole point of selection is that the last step is not automatically the
    best one. Selection is therefore non-destructive: it writes a pointer and
    leaves every checkpoint on disk.
    """
    root = Path(lora_dir) / f"lora_{brand}"
    pointer = root / SELECTED_FILE
    if not pointer.exists():
        return root
    try:
        chosen = Path(json.loads(pointer.read_text())["path"])
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError(f"{pointer} is unreadable ({exc}); re-run `make select BRAND={brand}`") from exc
    if not chosen.exists():
        raise ValueError(
            f"{pointer} points at {chosen}, which does not exist. "
            f"Re-run `make select BRAND={brand}`, or delete the pointer to use the final step."
        )
    return chosen


def cuda_sync() -> None:
    """Synchronize the default CUDA device, or do nothing off-GPU."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
# batching
# --------------------------------------------------------------------------- #
def chunked(items: Sequence[Any], size: int) -> Iterator[list[Any]]:
    if size < 1:
        raise ValueError(f"batch size must be >= 1, got {size}")
    for start in range(0, len(items), size):
        yield list(items[start:start + size])


# --------------------------------------------------------------------------- #
# the generator
# --------------------------------------------------------------------------- #
@dataclass
class GenResult:
    image: Any
    sidecar: Sidecar


class SdxlGenerator:
    """SDXL + brand LoRAs, driven one mode at a time.

    `pipe` is injectable: pass a real `StableDiffusionXLPipeline` or, in tests, a
    double that records the calls. When it is None the real pipeline is built on
    first use, following docs/06 §2.
    """

    def __init__(
        self,
        pipe: Any = None,
        *,
        config: dict | None = None,
        brands_dir: Path = BRANDS_DIR,
        lora_dir: Path = LORA_DIR,
        kits: dict[str, Any] | None = None,
        device: str = "cuda",
        sync: Callable[[], None] = cuda_sync,
        clock: Callable[[], float] = time.perf_counter,
        lcm_scheduler: Callable[[Any], Any] = default_lcm_scheduler,
    ) -> None:
        self.config = config or {}
        self.brands_dir = Path(brands_dir)
        # Injected kits win over a read from disk, and a read is cached. One
        # fewer YAML parse per batch, and a caller that already holds validated
        # kits -- the loop, the service -- does not hand this class a path and
        # hope it loads the same thing.
        self.kits: dict[str, Any] = dict(kits or {})
        self.lora_dir = Path(lora_dir)
        self.device = device
        self._sync = sync
        self._clock = clock
        self._lcm_scheduler = lcm_scheduler
        self._pipe = pipe
        self._default_scheduler = getattr(pipe, "scheduler", None) if pipe is not None else None
        self._loaded_adapters: set[str] = set()

        generation = self.config.get("generation") or {}
        self.resolution = int(generation.get("resolution", 1024))
        self.batch_size = int(generation.get("batch_size", 4))

    # -- construction ------------------------------------------------------ #
    def _build_pipe(self) -> Any:
        import torch
        from diffusers import AutoencoderKL, StableDiffusionXLPipeline

        models = self.config.get("models") or {}
        vae = AutoencoderKL.from_pretrained(
            models.get("vae", "madebyollin/sdxl-vae-fp16-fix"), torch_dtype=torch.float16
        )
        pipe = StableDiffusionXLPipeline.from_pretrained(
            models.get("sdxl", "stabilityai/stable-diffusion-xl-base-1.0"),
            vae=vae,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        ).to(self.device)
        return pipe

    @property
    def pipe(self) -> Any:
        if self._pipe is None:
            self._pipe = self._build_pipe()
            self._default_scheduler = self._pipe.scheduler
        return self._pipe

    def load_adapters(self, brands: Sequence[str], *, with_lcm: bool = True) -> None:
        """Load each brand LoRA under a named adapter, plus LCM-LoRA (docs/06 §2)."""
        for brand in brands:
            name = f"brand_{brand}"
            if name in self._loaded_adapters:
                continue
            path = resolve_lora_path(brand, self.lora_dir)
            if not path.exists():
                raise ValueError(
                    f"no trained LoRA at {path}. Run `make train BRAND={brand}` first (T03)."
                )
            self.load_adapter(name, path)
        if with_lcm and LCM_ADAPTER not in self._loaded_adapters:
            self.pipe.load_lora_weights(
                (self.config.get("models") or {}).get("lcm_lora", LCM_REPO), adapter_name=LCM_ADAPTER
            )
            self._loaded_adapters.add(LCM_ADAPTER)

    def load_adapter(self, name: str, path: Path) -> None:
        """Load one LoRA under an explicit adapter name.

        Checkpoint selection loads several LoRAs for the same brand -- one per
        checkpoint -- so the adapter name cannot be derived from the brand id.
        """
        path = Path(path)
        if not path.exists():
            raise ValueError(f"no LoRA weights at {path}")
        if name in self._loaded_adapters:
            return
        self.pipe.load_lora_weights(str(path), adapter_name=name)
        self._loaded_adapters.add(name)

    # -- mode selection ----------------------------------------------------- #
    def apply_mode(self, settings: ModeSettings) -> None:
        """Set adapters and scheduler for a mode, leaving the pipeline ready."""
        pipe = self.pipe
        if not settings.uses_lora:
            pipe.disable_lora()
        else:
            pipe.enable_lora()
            names = [n for n, _ in settings.adapters]
            weights = [w for _, w in settings.adapters]
            missing = [n for n in names if n not in self._loaded_adapters]
            if missing and self._loaded_adapters:
                raise ValueError(f"adapters not loaded: {missing}; call load_adapters() first")
            pipe.set_adapters(names, adapter_weights=weights)

        if settings.scheduler == "lcm":
            pipe.scheduler = self._lcm_scheduler(self._default_scheduler.config)
        elif self._default_scheduler is not None:
            # Restore the default: a previous lora_lcm call left LCMScheduler in
            # place, and 30 steps on it would not be the 30-step baseline.
            pipe.scheduler = self._default_scheduler

    # -- generation --------------------------------------------------------- #
    def generate(
        self,
        records: Sequence[dict],
        *,
        brand: str,
        mode: str,
        seed_index: int = 0,
        attempt: int = 1,
        adapter_weight: float | None = None,
        cfg: float | None = None,
        adapter_name: str | None = None,
    ) -> list[GenResult]:
        """Generate one image per prompt record, batched, with timed GPU work."""
        settings = mode_settings(
            mode, brand, self.config,
            adapter_weight=adapter_weight, cfg=cfg, adapter_name=adapter_name,
        )
        self.apply_mode(settings)
        kit = self.kit(brand)

        results: list[GenResult] = []
        for batch in chunked(list(records), self.batch_size):
            texts = [prompt_for_mode(r, mode) for r in batch]
            negatives = [r.get("negative_prompt") or kit.default_negative_prompt for r in batch]
            seeds = [self._seed_of(r, seed_index) for r in batch]
            generators = self._generators(seeds)

            with SynchronizedTimer(self._sync, self._clock) as timer:
                images = self.pipe(
                    prompt=texts,
                    negative_prompt=negatives,
                    generator=generators,
                    height=self.resolution,
                    width=self.resolution,
                    num_inference_steps=settings.steps,
                    guidance_scale=settings.cfg,
                ).images

            per_image = float(timer.seconds) / len(batch)
            for record, image, text, negative, seed in zip(batch, images, texts, negatives, seeds):
                results.append(
                    GenResult(
                        image=image,
                        sidecar=Sidecar(
                            image=image_name(record["id"], attempt),
                            prompt_id=record["id"],
                            brand=brand,
                            split=record.get("split", "unknown"),
                            mode=mode,
                            prompt=record["prompt"],
                            prompt_sent=text,
                            negative_prompt=negative,
                            seed=seed,
                            steps=settings.steps,
                            cfg=settings.cfg,
                            gpu_s=per_image,
                            attempt=attempt,
                            adapter_weights=settings.adapter_weights,
                        ),
                    )
                )
        return results

    def kit(self, brand: str) -> Any:
        """The brand kit, injected or loaded once from `brands_dir`."""
        kit = self.kits.get(brand)
        if kit is None:
            kit = load_kit(brand, self.brands_dir)
            self.kits[brand] = kit
        return kit

    @staticmethod
    def _seed_of(record: dict, seed_index: int) -> int:
        seeds = record.get("seeds") or []
        if seed_index >= len(seeds):
            raise ValueError(
                f"prompt {record.get('id')!r} has {len(seeds)} seeds, no index {seed_index}. "
                "seeds_per_prompt in configs/default.yaml controls this (docs/02 §3.2)."
            )
        return int(seeds[seed_index])

    def _generators(self, seeds: Sequence[int]) -> Any:
        try:
            import torch
        except ImportError:
            return list(seeds)
        return [torch.Generator(self.device).manual_seed(int(s)) for s in seeds]


def image_name(prompt_id: str, attempt: int = 1) -> str:
    """`<prompt_id>.png`, with the attempt suffixed only for loop retries."""
    return f"{prompt_id}.png" if attempt <= 1 else f"{prompt_id}_a{attempt}.png"


def write_results(results: Sequence[GenResult], out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for result in results:
        path = out_dir / result.sidecar.image
        result.image.save(path)
        result.sidecar.write(out_dir)
        paths.append(path)
    return paths


def pending_records(records: Sequence[dict], out_dir: Path, attempt: int = 1) -> list[dict]:
    """Records with no image yet, so an interrupted GPU run resumes cheaply."""
    out_dir = Path(out_dir)
    return [r for r in records if not (out_dir / image_name(r["id"], attempt)).exists()]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def generate_set(
    brand: str,
    mode: str,
    prompts_path: Path,
    out_dir: Path,
    *,
    seed_index: int = 0,
    limit: int | None = None,
    overwrite: bool = False,
    generator: SdxlGenerator | None = None,
    config: dict | None = None,
    brands_dir: Path = BRANDS_DIR,
) -> Path:
    config = config if config is not None else {}
    records = read_jsonl(Path(prompts_path))
    if limit:
        records = records[:limit]
    todo = records if overwrite else pending_records(records, out_dir)
    if not todo:
        print(f"{out_dir}: all {len(records)} images already generated")
        return Path(out_dir)

    generator = generator or SdxlGenerator(config=config, brands_dir=brands_dir)
    if mode != "base":
        generator.load_adapters([brand], with_lcm=(mode == "lora_lcm"))

    results = generator.generate(todo, brand=brand, mode=mode, seed_index=seed_index)
    write_results(results, out_dir)
    total = sum(r.sidecar.gpu_s for r in results)
    print(
        f"{out_dir}: {len(results)} images, {total:.1f} GPU-s "
        f"({total / max(len(results), 1):.2f} s/image, mode {mode}, seed index {seed_index})"
    )
    return Path(out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate images with SDXL + brand LoRAs (docs/02 §3.4).")
    parser.add_argument("--brand")
    parser.add_argument("--mode", choices=list(MODES), default="lora")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--limit", type=int, help="generate only the first N prompts (for a smoke test)")
    parser.add_argument("--overwrite", action="store_true", help="regenerate images that already exist")
    parser.add_argument("--all-test-sets", action="store_true", help="G0/G1/G2 on test prompts, every brand")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    parser.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    try:
        if args.all_test_sets:
            # One generator, so SDXL and every adapter load once for all 6 sets.
            generator = SdxlGenerator(config=config, brands_dir=args.brands_dir)
            brands = config.get("brands") or []
            generator.load_adapters(brands, with_lcm=True)
            for brand in brands:
                for mode in MODES:
                    generate_set(
                        brand, mode,
                        args.prompts_dir / f"test_{brand}.jsonl",
                        args.gen_dir / f"test_{brand}_{mode}",
                        seed_index=args.seed_index, overwrite=args.overwrite,
                        generator=generator, config=config, brands_dir=args.brands_dir,
                    )
            return 0

        if not (args.brand and args.prompts and args.out):
            parser.error("pass --brand, --prompts and --out, or --all-test-sets")
        generate_set(
            args.brand, args.mode, args.prompts, args.out,
            seed_index=args.seed_index, limit=args.limit, overwrite=args.overwrite,
            config=config, brands_dir=args.brands_dir,
        )
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
