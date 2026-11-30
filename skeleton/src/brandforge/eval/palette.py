"""Palette adherence: share of pixels whose nearest brand color is within a CIEDE2000 threshold.

Tested in tests/test_palette.py (on-palette -> 1.0, off-palette -> 0.0, half/half -> 0.5).
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab


def hex_to_rgb01(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64) / 255.0


def palette_lab(palette_hex: list[str]) -> np.ndarray:
    rgb = np.stack([hex_to_rgb01(h) for h in palette_hex])[None, :, :]   # (1, K, 3)
    return rgb2lab(rgb).reshape(1, -1, 3)


def palette_adherence(img: Image.Image, palette_hex: list[str], de_threshold: float = 20.0, size: int = 128) -> float:
    x = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float64) / 255.0
    lab = rgb2lab(x).reshape(-1, 1, 3)                       # (P, 1, 3)
    pal = palette_lab(palette_hex)                           # (1, K, 3)
    shape = (lab.shape[0], pal.shape[1], 3)
    de = deltaE_ciede2000(np.broadcast_to(lab, shape), np.broadcast_to(pal, shape))  # (P, K)
    return float((de.min(axis=1) < de_threshold).mean())
