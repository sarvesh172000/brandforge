import numpy as np
import pytest
from PIL import Image

from brandforge.eval.palette import palette_adherence

PAL = ["#0B3D91", "#FC3D21", "#F5F1E8", "#1B1B1B"]


def test_on_palette_is_one():
    assert palette_adherence(Image.new("RGB", (256, 256), (11, 61, 145)), PAL) == pytest.approx(1.0)


def test_off_palette_is_zero():
    assert palette_adherence(Image.new("RGB", (256, 256), (40, 200, 90)), PAL) == pytest.approx(0.0)


def test_half_and_half():
    top = np.full((128, 256, 3), (252, 61, 33), np.uint8)
    bottom = np.full((128, 256, 3), (40, 200, 90), np.uint8)
    img = Image.fromarray(np.concatenate([top, bottom]))
    assert palette_adherence(img, PAL) == pytest.approx(0.5, abs=0.01)
