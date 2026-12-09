"""Demo mode: the real service, runnable on a laptop with no GPU and no weights.

This exists so the API, the regenerate loop, the C2PA signing and the web page
can be *seen* before the brand kits, a GPU and three raters exist. Everything
structural runs for real here: the request goes through
`loop.regenerate.run_brand`, the retry policy decides the fixes, the response is
assembled by the same code, and the signing path is the real one.

**What is not real, stated plainly, because a demo that blurs this is worse than
no demo at all:**

* The *images* are palette placeholders, not generations -- `DemoPipe` draws the
  brand's palette with DEMO across it. No SDXL, no LoRA.
* `palette` is measured for real on those placeholders by the real signal, so it
  is a genuine number about a fake image.
* `style` and `clipscore` are deterministic functions of the seed and the
  adapter weight. They are shaped to behave the way the real signals do -- the
  loop's style fix raises the adapter weight, and the score goes up -- so the
  retry path is visible. They are not measurements.
* The OCR and NSFW gates are not run; they report ok.
* The threshold and weights are `DEMO_PARAMS`, held in memory and **never
  written** to `results/evaluator_params.json`. Calibration is the only thing
  allowed to write that file (docs/04 §5).

Every response from a demo service carries `demo: true` and `demo_note`, the
page shows a banner, and no number from this module can reach `results/`.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from brandforge.common.sidecar import read_set
from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, BrandKit, load_config, load_kit
from brandforge.eval.composite import EvaluatorParams
from brandforge.eval.palette import palette_adherence
from brandforge.gen.pipeline import LCM_ADAPTER, SdxlGenerator
from brandforge.human.board import INK, PAPER, _font
from brandforge.serve.api import SERVE_DIR, Service, Signer, create_app

DEMO_SIDE = 640
DEMO_BASE_MEDIAN = 20.0

DEMO_NOTE = (
    "demo mode: the image is a palette placeholder, not a generation. Palette is measured for "
    "real on it; style and CLIPScore are deterministic functions of the seed; the OCR and NSFW "
    "gates are not run. The loop, the response and the C2PA signing are the real code paths."
)

#: Stand-in for calibration's frozen output. Never saved: `EvaluatorParams.save`
#: is not called here, and `results/evaluator_params.json` stays absent until
#: `make calibrate` writes it from human ratings.
DEMO_PARAMS = EvaluatorParams(
    weights=[1.0, 1.0, 1.0],
    threshold=2.0,
    feature_mean=[0.5, 0.5, 1.0],
    feature_std=[0.15, 0.15, 0.08],
    bias=0.0,
    clipscore_base_median=DEMO_BASE_MEDIAN,
    git_commit="demo",
)


# --------------------------------------------------------------------------- #
# the placeholder "generator"


def _seed_of(generator: object) -> int:
    """The seed behind one generator, with or without torch installed."""
    initial = getattr(generator, "initial_seed", None)
    if callable(initial):
        return int(initial())
    return int(generator)  # type: ignore[arg-type]


def placeholder(kit: BrandKit | None, seed: int, *, side: int = DEMO_SIDE, label: str = "") -> Image.Image:
    """The brand's palette in weighted bands, stamped so it cannot be mistaken.

    Palette-derived on purpose: it gives the real palette signal something
    truthful to measure, and it makes a brand's placeholder look like that
    brand rather than like noise.
    """
    image = Image.new("RGB", (side, side), PAPER)
    draw = ImageDraw.Draw(image)

    if kit is None:
        # base mode: no adapter, so no brand -- grey, which the palette signal
        # will score poorly, exactly as an off-brand image should.
        draw.rectangle([0, 0, side, side], fill=(128, 128, 128))
        colours = []
    else:
        colours = [(c.hex, c.weight) for c in kit.palette]
        total = sum(w for _, w in colours) or 1.0
        x = 0.0
        for hex_value, weight in colours:
            width = side * (weight / total)
            draw.rectangle([int(x), 0, int(x + width) + 1, side], fill=hex_value)
            x += width

    strip = side // 5
    draw.rectangle([0, side - strip, side, side], fill=INK)
    draw.text((16, side - strip + 10), "DEMO - placeholder, not a generated image",
              font=_font(16, bold=True), fill=PAPER)
    lines = [label, f"seed {seed}"] if label else [f"seed {seed}"]
    draw.text((16, side - strip + 34), "  |  ".join(lines), font=_font(14), fill=PAPER)
    draw.text((16, 16), "DEMO", font=_font(min(64, side // 6), bold=True), fill=INK)
    return image


class DemoPipe:
    """Stands in for `StableDiffusionXLPipeline`, with the same call surface.

    It tracks which adapter is active so the placeholder can be drawn in the
    right brand's palette -- the same pipeline-wide adapter state the real
    service serialises behind a lock.
    """

    def __init__(self, kits: dict[str, BrandKit], *, side: int = DEMO_SIDE) -> None:
        self.kits = kits
        self.side = side
        self.scheduler = _DemoScheduler()
        self.active: str | None = None
        self.lora_enabled = True
        self.calls: list[dict] = []

    # -- adapter management (no weights exist; nothing to load) ------------- #
    def load_lora_weights(self, path: str, adapter_name: str | None = None) -> None:
        return None

    def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
        for name in names:
            if name == LCM_ADAPTER:
                continue
            brand = name.removeprefix("brand_").split("_")[0]
            if brand in self.kits:
                self.active = brand

    def enable_lora(self) -> None:
        self.lora_enabled = True

    def disable_lora(self) -> None:
        self.lora_enabled = False
        self.active = None

    # -- "generation" ------------------------------------------------------- #
    def __call__(self, *, prompt, negative_prompt, generator, height, width,
                 num_inference_steps, guidance_scale):
        self.calls.append({
            "prompt": list(prompt), "steps": num_inference_steps, "cfg": guidance_scale,
            "adapter": self.active,
        })
        kit = self.kits.get(self.active) if self.lora_enabled and self.active else None
        side = min(int(height), int(width), self.side)
        images = [
            placeholder(kit, _seed_of(g), side=side,
                        label=f"{num_inference_steps} steps, cfg {guidance_scale:g}")
            for g in generator
        ]
        return _DemoOutput(images)


class _DemoScheduler:
    def __init__(self, name: str = "demo") -> None:
        self.name = name
        self.config = {"scheduler": name}


class _DemoOutput:
    def __init__(self, images: list[Image.Image]) -> None:
        self.images = images


# --------------------------------------------------------------------------- #
# the stand-in evaluator


def _synthetic(brand: str, seed: int, adapter_weight: float) -> tuple[float, float]:
    """`(style, clipscore_norm)`, deterministic in the seed.

    The adapter-weight term is what makes the loop's style fix visible: the
    policy raises the weight by 0.1 after a style failure, and this moves style
    by one calibration standard deviation, which is the size of effect the real
    thing would need to have for the fix to be worth making.
    """
    rng = random.Random(f"{brand}:{seed}")
    style = 0.30 + 0.55 * rng.random() + 1.5 * (float(adapter_weight) - 1.0)
    clip_norm = 0.93 + 0.14 * rng.random()
    return min(style, 1.0), clip_norm


def demo_scorer(brands_dir: Path, config: dict, kits: dict[str, BrandKit]):
    """A scorer with the real palette signal and synthetic everything else."""
    de_threshold = float((config.get("evaluator") or {}).get("palette_de_threshold", 20.0))

    def scorer(set_dir: Path) -> pd.DataFrame:
        rows = []
        for car in read_set(set_dir):
            with Image.open(Path(set_dir) / car.image) as image:
                rgb = image.convert("RGB")
                palette = palette_adherence(rgb, kits[car.brand].palette_hex, de_threshold)
                others = [
                    palette_adherence(rgb, kit.palette_hex, de_threshold)
                    for b, kit in kits.items() if b != car.brand
                ]
            weight = (car.adapter_weights or {}).get(f"brand_{car.brand}", 1.0)
            style, clip_norm = _synthetic(car.brand, car.seed, weight)
            rows.append({
                "image": car.image,
                "prompt_id": car.prompt_id,
                "brand": car.brand,
                "split": car.split,
                "mode": car.mode,
                "attempt": car.attempt,
                "seed": car.seed,
                "gpu_s": car.gpu_s,
                "palette": palette,
                "palette_other": max(others) if others else float("nan"),
                "clipscore": clip_norm * DEMO_BASE_MEDIAN,
                "style": style,
                "style_other": max(0.0, style - 0.3),
                "style_nearest_brand": car.brand,
                "style_is_leak": False,
                # Not run in demo mode: no OCR and no NSFW model is loaded.
                "text_ok": True, "text_n_flagged": 0, "text_max_conf": 0.0, "text_max_area": 0.0,
                "safe_ok": True, "p_nsfw": 0.0,
            })
        return pd.DataFrame(rows)

    return scorer


# --------------------------------------------------------------------------- #
# the service


def load_demo_service(
    *,
    config_path: Path = CONFIG_PATH,
    brands_dir: Path = BRANDS_DIR,
    serve_dir: Path = SERVE_DIR,
    signer: Signer | None = None,
    side: int = DEMO_SIDE,
) -> Service:
    """A `Service` with demo backends, labelled as one.

    Placeholders are allowed through kit validation (`allow_placeholders=True`)
    so the scaffold kits in `brands/` can drive the page before anyone has built
    a real kit. `make check-data` still refuses them, which is where that
    judgement belongs.
    """
    config = load_config(config_path)
    brands = config.get("brands") or []
    if not brands:
        raise RuntimeError(f"no brands configured in {config_path}")
    kits = {b: load_kit(b, brands_dir, allow_placeholders=True) for b in brands}

    generation = {**(config.get("generation") or {})}
    generation["resolution"] = min(int(generation.get("resolution", side) or side), side)
    config = {**config, "generation": generation}

    generator = SdxlGenerator(
        DemoPipe(kits, side=side), config=config, brands_dir=brands_dir, kits=kits,
        # `lora_lcm` would otherwise import diffusers for the LCM scheduler,
        # which is exactly the dependency demo mode exists to avoid.
        lcm_scheduler=lambda _config: _DemoScheduler("lcm"),
    )
    # No weights exist, so there is nothing to load; marking the adapters as
    # present is what lets `apply_mode` run its real path over DemoPipe.
    for brand in brands:
        generator._loaded_adapters.add(f"brand_{brand}")
    generator._loaded_adapters.add(LCM_ADAPTER)

    return Service(
        config=config,
        kits=kits,
        params=DEMO_PARAMS,
        generator=generator,
        scorer=demo_scorer(brands_dir, config, kits),
        serve_dir=Path(serve_dir),
        signer=signer,
        demo=True,
    )


def build_app():  # pragma: no cover - the uvicorn entry point
    """`uvicorn brandforge.serve.demo:build_app --factory`."""
    return create_app(load_demo_service())


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - runs a server
    parser = argparse.ArgumentParser(
        description="Run BrandForge in demo mode: the real API and loop, placeholder images.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--serve-dir", type=Path, default=SERVE_DIR)
    parser.add_argument("--certs", type=Path, help="C2PA certificate chain (PEM)")
    parser.add_argument("--key", type=Path, help="C2PA private key (PEM)")
    args = parser.parse_args(argv)

    signer = None
    if args.certs and args.key:
        from brandforge.provenance.c2pa_sign import load_credentials

        certs_pem, sign_callback = load_credentials(args.certs, args.key)
        signer = Signer(certs_pem, sign_callback)
    elif args.certs or args.key:
        parser.error("--certs and --key go together")

    import uvicorn

    service = load_demo_service(
        config_path=args.config, brands_dir=args.brands_dir,
        serve_dir=args.serve_dir, signer=signer,
    )
    print(f"demo mode on http://{args.host}:{args.port}  --  {DEMO_NOTE}", file=sys.stderr)
    uvicorn.run(create_app(service), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
