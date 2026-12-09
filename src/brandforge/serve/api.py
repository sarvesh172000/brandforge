"""FastAPI service: one request through the batch pipeline's own loop (docs/02 §3.11).

`POST /generate` does not reimplement the verify-and-regenerate policy -- it
writes the request as a one-prompt file and calls `loop.regenerate.run_brand`,
the same function `make loop` runs over 200 prompts. Anything else would give
the demo a second policy to drift from the measured one, and every number this
service reports would then describe code that no experiment ever evaluated.

Three properties are worth stating, because each is a way the service could
quietly lie:

* **It refuses to start without frozen evaluator parameters.** Uncalibrated,
  the composite has no threshold, so every image comes back undecided -- and a
  service that answered `accepted: true` to an undecided image would be the
  worst possible failure here. `Service.load` fails with the command to run.
* **`c2pa` is true only after the file has been read back.** Signing is
  attempted, the manifest is parsed again and compared field by field with the
  attempt record, and only then does the response claim a credential.
* **A request that never passed returns no `image_path`.** The best attempt is
  still on disk and named in `flagged_image_path`, but the field a caller is
  going to treat as "the result" stays null when the loop did not accept one.

Generation is serialized behind a lock. `set_adapters` is pipeline-wide state:
two concurrent requests for different brands on one pipeline would race over
which adapter is active, and the loser would be served another brand's style.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, BrandKit, load_config, load_kit
from brandforge.data.prompts import SEED_MAX
from brandforge.eval.composite import EvaluatorParams, NotCalibratedError
from brandforge.gen.pipeline import image_name
from brandforge.loop.regenerate import ACCEPTED_DIR, AttemptRecord, LoopOutcome, run_brand
from brandforge.provenance.c2pa_sign import (
    build_manifest,
    compliance_assertion,
    lora_sha256,
    read_manifest,
    sign_file,
    to_jpeg,
    verify_against_log,
)

SERVE_DIR = Path("runs/serve")
LORA_DIR = Path("runs")
WEB_DIR = Path(__file__).parent / "web"
MAX_PROMPT_CHARS = 400
MAX_ATTEMPTS_LIMIT = 5
#: `req_` + 12 hex, as `generate()` mints them. The image route accepts nothing
#: else, so a request id can never be read as a path.
REQUEST_ID_PATTERN = re.compile(r"^req_[0-9a-f]{12}$")

#: `base` is a research baseline, not a product mode: it has no adapter, so the
#: style fix in the loop would raise an adapter weight that nothing reads.
ServeMode = Literal["lora", "lora_lcm"]


# --------------------------------------------------------------------------- #
# Schemas


class GenerateRequest(BaseModel):
    # extra="forbid": a client that misspells `max_attempts` gets a 422 rather
    # than three attempts it did not ask for.
    model_config = ConfigDict(extra="forbid")

    brand_id: str = Field(min_length=1, max_length=64)
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    mode: ServeMode = "lora"
    max_attempts: int = Field(default=3, ge=1, le=MAX_ATTEMPTS_LIMIT)
    seed: int | None = Field(default=None, ge=0, le=SEED_MAX)


class Scores(BaseModel):
    palette: float
    style: float
    clipscore: float
    clipscore_norm: float
    composite: float
    threshold: float
    text_ok: bool
    safe_ok: bool
    passed: bool

    @classmethod
    def of(cls, record: AttemptRecord, threshold: float) -> Scores:
        return cls(
            palette=record.palette, style=record.style, clipscore=record.clipscore,
            clipscore_norm=record.clipscore_norm, composite=record.composite,
            threshold=threshold, text_ok=record.text_ok, safe_ok=record.safe_ok,
            passed=record.passed,
        )


class AttemptView(BaseModel):
    attempt: int
    seed: int
    adapter_weight: float
    passed: bool
    fail_reasons: list[str]
    next_fix: str
    gpu_s: float
    eval_s: float
    scores: Scores


class GenerateResponse(BaseModel):
    request_id: str
    brand_id: str
    prompt: str
    mode: str
    seed: int
    accepted: bool
    attempts: int
    image_path: str | None
    flagged_image_path: str | None
    scores: Scores | None
    gpu_seconds: float
    generation_seconds: float
    evaluation_seconds: float
    c2pa: bool
    signed_path: str | None = None
    c2pa_note: str | None = None
    attempt_log: list[AttemptView]
    #: True when the images are placeholders and the evaluator is the stand-in
    #: (see brandforge.serve.demo). Never omitted, so a caller cannot mistake a
    #: demo response for a measurement.
    demo: bool = False
    demo_note: str | None = None


class BrandView(BaseModel):
    id: str
    display_name: str
    industry: str
    trigger: str
    palette: list[str]
    palette_words: list[str]


class Health(BaseModel):
    status: str
    brands: list[str]
    calibrated: bool
    threshold: float
    c2pa: bool
    base_model: str | None
    demo: bool = False
    demo_note: str | None = None


# --------------------------------------------------------------------------- #
# Service


class UnknownBrand(KeyError):
    """Raised for a brand the service was not started with."""


@dataclass
class Signer:
    """C2PA credentials, or nothing. Without one the service says `c2pa: false`."""

    certs_pem: str
    sign_callback: Callable[[bytes], bytes]
    lora_dir: Path = LORA_DIR
    tsa_url: str | None = None


@dataclass
class Service:
    """Everything a request needs, loaded once.

    The generator and the scorer are injected rather than constructed here, so
    the endpoints can be tested without several gigabytes of weights -- the same
    arrangement the evaluator and the loop use.
    """

    config: dict
    kits: dict[str, BrandKit]
    params: EvaluatorParams
    generator: object
    scorer: Callable[[Path], pd.DataFrame]
    serve_dir: Path = SERVE_DIR
    signer: Signer | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    #: Set only by `brandforge.serve.demo`. Every response says so.
    demo: bool = False

    @classmethod
    def load(
        cls,
        *,
        config_path: Path = CONFIG_PATH,
        brands_dir: Path = BRANDS_DIR,
        serve_dir: Path = SERVE_DIR,
        signer: Signer | None = None,
    ) -> Service:
        """Build the real service: config, kits, frozen params, SDXL, evaluator."""
        config = load_config(config_path)
        brands = config.get("brands") or []
        if not brands:
            raise RuntimeError(f"no brands configured in {config_path}")
        kits = {b: load_kit(b, brands_dir) for b in brands}

        params_path = Path((config.get("evaluator") or {}).get(
            "params_file", "results/evaluator_params.json"))
        try:
            params = EvaluatorParams.load(params_path)
        except NotCalibratedError as exc:
            raise RuntimeError(
                f"{exc} The service will not start uncalibrated: with no frozen threshold "
                "every image comes back undecided, and an undecided image must never be "
                "served as accepted. Run `make calibrate` first."
            ) from exc

        from brandforge.eval.run import score_set
        from brandforge.gen.pipeline import SdxlGenerator

        generator = SdxlGenerator(config=config)
        generator.load_adapters(list(brands), with_lcm=True)

        def scorer(set_dir: Path) -> pd.DataFrame:
            return score_set(set_dir, brands_dir=brands_dir, config=config, params=params)

        return cls(config, kits, params, generator, scorer, Path(serve_dir), signer)

    # -- requests ---------------------------------------------------------- #

    def brand_views(self) -> list[BrandView]:
        return [
            BrandView(
                id=kit.id, display_name=kit.display_name, industry=kit.industry,
                trigger=kit.trigger, palette=list(kit.palette_hex),
                palette_words=list(kit.palette_words),
            )
            for kit in (self.kits[b] for b in sorted(self.kits))
        ]

    @property
    def demo_note(self) -> str | None:
        """What is not real about a demo response, in one sentence."""
        if not self.demo:
            return None
        from brandforge.serve.demo import DEMO_NOTE

        return DEMO_NOTE

    def health(self) -> Health:
        return Health(
            status="ok",
            brands=sorted(self.kits),
            calibrated=True,
            threshold=self.params.threshold,
            c2pa=self.signer is not None,
            base_model=(self.config.get("models") or {}).get("sdxl"),
            demo=self.demo,
            demo_note=self.demo_note,
        )

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        kit = self.kits.get(request.brand_id)
        if kit is None:
            raise UnknownBrand(request.brand_id)

        request_id = f"req_{uuid.uuid4().hex[:12]}"
        seed = request.seed if request.seed is not None else secrets.randbelow(SEED_MAX)
        out_dir = self.serve_dir / request_id
        prompts_path = _write_request(out_dir, request_id, request, kit, seed)

        # One at a time: `set_adapters` is pipeline-wide (see module docstring).
        with self.lock:
            outcome = run_brand(
                request.brand_id, prompts_path, out_dir,
                params=self.params, scorer=self.scorer, generator=self.generator, kit=kit,
                config=self.config, max_attempts=request.max_attempts, resume=False,
                mode=request.mode,
            )
        return self._respond(request_id, request, seed, outcome, out_dir)

    def _respond(
        self,
        request_id: str,
        request: GenerateRequest,
        seed: int,
        outcome: LoopOutcome,
        out_dir: Path,
    ) -> GenerateResponse:
        log = [r for r in outcome.log if r.prompt_id == request_id]
        accepted = outcome.accepted.get(request_id)
        threshold = self.params.threshold

        image_path = flagged_path = None
        if accepted is not None:
            image_path = str(out_dir / ACCEPTED_DIR / f"{request_id}.png")
        elif log:
            best = outcome.flagged.get(request_id) or log[-1]
            flagged_path = str(out_dir / f"attempt{best.attempt}" / image_name(request_id, best.attempt))

        signed_path = note = None
        c2pa = False
        if accepted is not None and image_path is not None:
            c2pa, signed_path, note = self._sign(accepted, Path(image_path), out_dir)
        elif accepted is not None:
            note = "no signer configured"

        return GenerateResponse(
            request_id=request_id,
            brand_id=request.brand_id,
            prompt=request.prompt,
            mode=request.mode,
            seed=seed,
            accepted=accepted is not None,
            attempts=len(log),
            image_path=image_path,
            flagged_image_path=flagged_path,
            scores=Scores.of(accepted or log[-1], threshold) if log else None,
            gpu_seconds=float(sum(r.seconds for r in log)),
            generation_seconds=float(sum(r.gpu_s for r in log)),
            evaluation_seconds=float(sum(r.eval_s for r in log)),
            c2pa=c2pa,
            signed_path=signed_path,
            c2pa_note=note,
            demo=self.demo,
            demo_note=self.demo_note,
            attempt_log=[
                AttemptView(
                    attempt=r.attempt, seed=r.seed, adapter_weight=r.adapter_weight,
                    passed=r.passed, fail_reasons=list(r.fail_reasons), next_fix=r.next_fix,
                    gpu_s=r.gpu_s, eval_s=r.eval_s, scores=Scores.of(r, threshold),
                )
                for r in log
            ],
        )

    def _sign(self, record: AttemptRecord, source: Path, out_dir: Path) -> tuple[bool, str | None, str | None]:
        """Sign the delivered image and read it back. Never raises into a response.

        A failure here is worth reporting but not worth discarding the image
        over: the generation succeeded and the caller should hear both facts.
        """
        if self.signer is None:
            return False, None, "no signer configured"
        destination = out_dir / f"{record.prompt_id}.jpg"
        try:
            assertion = compliance_assertion(
                record,
                base_model=(self.config.get("models") or {}).get("sdxl"),
                lora_hash=lora_sha256(record.brand, self.signer.lora_dir),
                threshold=self.params.threshold,
            )
            jpeg = to_jpeg(source, out_dir / f"{record.prompt_id}.unsigned.jpg")
            sign_file(
                build_manifest(destination.name, assertion), jpeg, destination,
                self.signer.certs_pem, self.signer.sign_callback, tsa_url=self.signer.tsa_url,
            )
            jpeg.unlink(missing_ok=True)
            report = read_manifest(destination)
            problems = verify_against_log(report, assertion)
        except Exception as exc:                      # noqa: BLE001 - reported, not swallowed
            return False, None, f"signing failed: {type(exc).__name__}: {exc}"
        if problems:
            return False, str(destination), "; ".join(problems)
        note = None if report.signer_trusted else "signed with a development certificate (untrusted)"
        return True, str(destination), note


def delivered_image(serve_dir: Path, request_id: str) -> Path | None:
    """The image for one request: the accepted one, else its last attempt.

    `request_id` is matched against `REQUEST_ID_PATTERN` before it touches the
    filesystem, so the route cannot be walked out of `serve_dir`.
    """
    if not REQUEST_ID_PATTERN.match(request_id):
        return None
    out_dir = Path(serve_dir) / request_id
    accepted = out_dir / ACCEPTED_DIR / f"{request_id}.png"
    if accepted.exists():
        return accepted
    attempts = sorted(out_dir.glob("attempt*/*.png"))
    return attempts[-1] if attempts else None


def _write_request(
    out_dir: Path,
    request_id: str,
    request: GenerateRequest,
    kit: BrandKit,
    seed: int,
) -> Path:
    """The request as a one-prompt file, in the format `run_brand` reads.

    Seeds are consecutive from the request's own seed, so a caller who passes
    `seed` gets the same three attempts back -- the service is as reproducible
    as the batch pipeline, which is the only way a bug report about it can be
    acted on.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "id": request_id,
        "brand": kit.id,
        "split": "serve",
        "prompt": request.prompt,
        "trigger": kit.trigger,
        "negative_prompt": kit.default_negative_prompt,
        "seeds": [(seed + i) % SEED_MAX for i in range(request.max_attempts)],
    }
    path = out_dir / "request.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n")
    return path


# --------------------------------------------------------------------------- #
# App


def create_app(service: Service, *, web_dir: Path = WEB_DIR):
    """The three JSON endpoints, the image route, and the page that drives them."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse

    app = FastAPI(
        title="BrandForge",
        version="0.1.0",
        summary="Brand-safe image generation with a verify-and-regenerate loop.",
    )
    app.state.service = service

    @app.get("/health", response_model=Health)
    def health() -> Health:
        return service.health()

    @app.get("/brands", response_model=list[BrandView])
    def brands() -> list[BrandView]:
        return service.brand_views()

    @app.post("/generate", response_model=GenerateResponse)
    def generate(request: GenerateRequest) -> GenerateResponse:
        try:
            return service.generate(request)
        except UnknownBrand:
            raise HTTPException(
                status_code=404,
                detail=f"unknown brand {request.brand_id!r}; this service serves "
                       f"{sorted(service.kits)}",
            ) from None

    @app.get("/images/{request_id}")
    def image(request_id: str) -> FileResponse:
        """The delivered image, so a browser can show what the loop returned."""
        path = delivered_image(service.serve_dir, request_id)
        if path is None:
            raise HTTPException(status_code=404, detail=f"no image for {request_id!r}")
        return FileResponse(path, media_type="image/png")

    # Mounted last so it cannot shadow the routes above: FastAPI matches
    # registered routes before a mount, and this one is at the root.
    web_dir = Path(web_dir)
    if web_dir.is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


def build_app():  # pragma: no cover - the uvicorn entry point
    """`uvicorn brandforge.serve.api:build_app --factory`."""
    return create_app(Service.load())


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - runs a server
    import argparse

    parser = argparse.ArgumentParser(description="Run the BrandForge service (docs/02 §3.11).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--serve-dir", type=Path, default=SERVE_DIR)
    parser.add_argument("--certs", type=Path, help="C2PA certificate chain (PEM); without it c2pa is false")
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

    service = Service.load(config_path=args.config, brands_dir=args.brands_dir,
                           serve_dir=args.serve_dir, signer=signer)
    uvicorn.run(create_app(service), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
