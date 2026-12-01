"""Stand-ins for the four model-backed evaluator signals.

SigLIP, CLIP, EasyOCR and the NSFW classifier are several gigabytes of weights
between them. Everything around them -- caching, centroids, leakage, the gate
thresholds, the composite, aggregation -- is ordinary logic and is tested here
against stubs. The tests that genuinely need the real models are marked
`needs_models` in tests/test_eval_signals.py and skip when they are absent.
"""
from __future__ import annotations

import numpy as np


class StubEmbedder:
    """Deterministic embeddings keyed on image mean colour.

    Images that look alike embed alike, which is all the surrounding logic
    needs in order to be exercised: a brand's training images cluster, and an
    image drawn from another brand's palette lands elsewhere.
    """

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls = 0

    def __call__(self, images) -> np.ndarray:
        self.calls += 1
        out = []
        for image in images:
            arr = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
            mean = arr.reshape(-1, 3).mean(axis=0)
            vector = np.zeros(self.dim, dtype=np.float64)
            vector[:3] = mean
            vector[3] = float(arr.std())
            vector[4] = 1e-3  # keeps the vector non-degenerate for a black image
            out.append(vector)
        return np.asarray(out)


class PerceptualEmbedder:
    """Content-sensitive embeddings, for the near-duplicate tests.

    `StubEmbedder` keys on mean colour, which cannot tell a crop of an image
    from an unrelated image of the same brightness -- exactly the distinction a
    memorization check is built on. This one is a chroma direction (the RGB
    ratio, which a brightness change leaves alone and L2 normalization would
    otherwise discard) plus a coarse intensity grid folded against its own
    mirror, so it survives the crop, flip and brightness in `augment()` while
    still separating images that look different.

    It is a stand-in, not a model: paired with the hue-coded fixture images in
    `neardup_world`, near-duplicates are near *by construction*. These tests
    check the index, the threshold and the flag rates, not how well SigLIP
    actually detects memorization -- that is what the calibration metrics
    report at run time.
    """

    CHROMA_WEIGHT = 3.0

    def __init__(self, grid: int = 2) -> None:
        self.grid = grid
        self.calls = 0

    def __call__(self, images) -> np.ndarray:
        self.calls += 1
        out = []
        for image in images:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
            means = rgb.reshape(-1, 3).mean(axis=0)
            chroma = means / max(means.sum(), 1e-9) - 1 / 3
            cells = np.asarray(image.convert("L").resize((self.grid, self.grid)), dtype=np.float64) / 255.0
            grid = np.concatenate([np.minimum(cells, cells[:, ::-1]).ravel(),
                                   np.maximum(cells, cells[:, ::-1]).ravel()])
            out.append(np.concatenate([chroma * self.CHROMA_WEIGHT, grid - grid.mean()]))
        return np.asarray(out)


class StubClipScorer:
    """Returns a fixed score per prompt, so alignment is predictable."""

    def __init__(self, score: float = 24.0, per_prompt: dict[str, float] | None = None) -> None:
        self.score = score
        self.per_prompt = per_prompt or {}
        self.seen: list[str] = []

    def __call__(self, images, prompts) -> list[float]:
        self.seen.extend(prompts)
        return [self.per_prompt.get(p, self.score) for p in prompts]


class StubReader:
    """EasyOCR stand-in: returns whatever detections it was constructed with."""

    def __init__(self, detections=None) -> None:
        self.detections = detections or []
        self.calls = 0

    def readtext(self, _array):
        self.calls += 1
        return list(self.detections)


class StubClassifier:
    """transformers image-classification stand-in."""

    def __init__(self, p_nsfw: float = 0.01, labels=("normal", "nsfw")) -> None:
        self.p_nsfw = p_nsfw
        self.labels = labels

    def __call__(self, _image):
        return [
            {"label": self.labels[0], "score": 1.0 - self.p_nsfw},
            {"label": self.labels[1], "score": self.p_nsfw},
        ]


def box(x0: float, y0: float, x1: float, y1: float):
    """An EasyOCR-shaped quadrilateral."""
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class StubScheduler:
    """Stands in for a diffusers scheduler; only `.config` is ever touched."""

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self.config = {"scheduler": name}

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"StubScheduler({self.name!r})"


class StubPipe:
    """Records every call a mode makes, and returns deterministic images.

    Stands in for StableDiffusionXLPipeline so batching, adapter selection,
    seeding and timing can be tested without a GPU or 7 GB of weights.
    """

    def __init__(self, side: int = 64) -> None:
        self.side = side
        self.scheduler = StubScheduler()
        self.calls: list[dict] = []
        self.events: list[str] = []
        self.adapters: dict[str, float] | None = None
        self.lora_enabled = True
        self.loaded: list[tuple[str, str]] = []

    # -- adapter management -------------------------------------------------
    def load_lora_weights(self, path, adapter_name=None):
        self.loaded.append((str(path), adapter_name))
        self.events.append(f"load:{adapter_name}")

    def set_adapters(self, names, adapter_weights=None):
        weights = adapter_weights or [1.0] * len(names)
        self.adapters = dict(zip(names, weights))
        self.events.append("set_adapters:" + ",".join(names))

    def enable_lora(self):
        self.lora_enabled = True
        self.events.append("enable_lora")

    def disable_lora(self):
        self.lora_enabled = False
        self.adapters = None
        self.events.append("disable_lora")

    # -- generation ---------------------------------------------------------
    def __call__(self, *, prompt, negative_prompt, generator, height, width,
                 num_inference_steps, guidance_scale):
        from PIL import Image

        self.calls.append({
            "prompt": list(prompt),
            "negative_prompt": list(negative_prompt),
            "generator": list(generator),
            "height": height,
            "width": width,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
        })
        self.events.append(f"generate:{len(prompt)}")

        class _Out:
            pass

        out = _Out()
        # A distinct colour per seed, so a test can tell images apart.
        out.images = [
            Image.new("RGB", (self.side, self.side), (int(s) % 256, (int(s) // 256) % 256, 128))
            for s in generator
        ]
        return out


class RecordingClock:
    """A fake clock plus a sync that share one event log.

    Lets a test assert hard rule 7 directly: that the clock is never read while
    device work may still be queued.
    """

    def __init__(self, step: float = 2.0) -> None:
        self.now = 0.0
        self.step = step
        self.log: list[str] = []

    def sync(self) -> None:
        self.log.append("sync")

    def clock(self) -> float:
        self.log.append("clock")
        self.now += self.step
        return self.now


class CostClock:
    """A clock that only moves when the pipeline says work happened.

    `SynchronizedTimer` reads it on both sides of a generation call, so a timed
    region measures exactly what the stub charged for -- which makes a latency
    benchmark assertable to the decimal without a GPU.
    """

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def spend(self, seconds: float) -> None:
        self.now += seconds


class TimedStubPipe(StubPipe):
    """StubPipe that charges the clock for the work one call represents.

        cost = steps x batch x (2 if cfg > 1 else 1) x unit

    The guidance factor is the part worth modelling: classifier-free guidance
    runs the UNet a second time per step, so CFG 1.0 is not a small saving over
    CFG 1.5 -- it is half the work. A benchmark fixture that ignored it would
    make the fast path look the same at every CFG the sweep tries.

    `jitter` varies successive calls deterministically, so p50 and p95 differ.
    """

    def __init__(self, clock: CostClock, unit: float = 0.001, side: int = 64,
                 jitter: float = 0.0) -> None:
        super().__init__(side)
        self.clock = clock
        self.unit = unit
        self.jitter = jitter

    def __call__(self, **kwargs):
        out = super().__call__(**kwargs)
        guidance = 2 if kwargs["guidance_scale"] > 1.0 else 1
        cost = kwargs["num_inference_steps"] * len(kwargs["prompt"]) * guidance * self.unit
        if self.jitter:
            cost *= 1.0 + self.jitter * ((len(self.calls) - 1) % 5) / 4.0
        self.clock.spend(cost)
        return out
