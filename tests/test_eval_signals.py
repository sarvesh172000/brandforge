"""T05: the signals that genuinely need model weights.

These are the two checks the ticket names -- OCR must find text that is really
there, and a training image must sit closer to its own brand's centroid than to
the other's. Neither can be faked with a stub without testing nothing, so they
run against the real models and skip when those are not installed.

On the GPU box:  make test
Here they skip, because pulling SigLIP (~3.5 GB) and CLIP onto a laptop to run
a unit test is not a reasonable default.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from PIL import Image, ImageDraw

from brandforge.eval.style import SiglipEmbedder, centroid, cosine
from brandforge.eval.text import OcrGate


def _installed(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


needs_easyocr = pytest.mark.skipif(
    not _installed("easyocr"), reason="easyocr not installed; runs on the GPU box"
)
needs_siglip = pytest.mark.skipif(
    not _installed("torch", "transformers"),
    reason="torch/transformers not installed; runs on the GPU box",
)


def image_with_text(text: str = "SAMPLE", side: int = 512) -> Image.Image:
    """A plain frame with large rendered lettering, drawn with PIL."""
    img = Image.new("RGB", (side, side), (235, 235, 230))
    draw = ImageDraw.Draw(img)
    # The default bitmap font is small, so scale a rendered strip up to fill the
    # frame: the gate cares about box area, and tiny text would pass by design.
    strip = Image.new("RGB", (120, 20), (235, 235, 230))
    ImageDraw.Draw(strip).text((4, 4), text, fill=(10, 10, 10))
    img.paste(strip.resize((side - 80, int((side - 80) * 20 / 120)), Image.LANCZOS), (40, side // 3))
    del draw
    return img


def blank_image(side: int = 512) -> Image.Image:
    rng = np.random.default_rng(0)
    base = np.kron(rng.integers(90, 170, (8, 8)), np.ones((side // 8, side // 8)))
    return Image.fromarray(base.astype(np.uint8)).convert("RGB")


@needs_easyocr
@pytest.mark.slow
def test_ocr_detects_rendered_text():
    gate = OcrGate(gpu=False)
    assert not gate(image_with_text("SAMPLE")).text_ok


@needs_easyocr
@pytest.mark.slow
def test_ocr_passes_an_image_without_text():
    gate = OcrGate(gpu=False)
    assert gate(blank_image()).text_ok


@needs_siglip
@pytest.mark.slow
def test_training_image_is_closer_to_its_own_centroid(tmp_path):
    """The property the leakage metric rests on (docs/04 §2)."""
    from tests.fixtures.synthetic_kit import build_kit

    build_kit(tmp_path, "a", n_images=4, side=256, seed_offset=0)
    build_kit(tmp_path, "b", n_images=4, side=256, seed_offset=900, trigger="synb style")
    embedder = SiglipEmbedder(device="cpu")

    from brandforge.eval.style import training_image_paths

    a_paths = training_image_paths("a", tmp_path / "brands")
    b_paths = training_image_paths("b", tmp_path / "brands")
    a_emb = embedder.encode_paths(a_paths)
    b_emb = embedder.encode_paths(b_paths)

    # Hold out the first image of brand a, so it is not in its own centroid.
    own = centroid(a_emb[1:])
    other = centroid(b_emb)
    held_out = a_emb[0]
    assert float(cosine(np.atleast_2d(held_out), own)[0]) > float(
        cosine(np.atleast_2d(held_out), other)[0]
    )
