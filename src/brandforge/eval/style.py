"""Brand style similarity via SigLIP embeddings (docs/02 §3.5, docs/06 §3).

A brand's style reference is the centroid of its training images' L2-normalized
SigLIP embeddings. An image scores `style` = cosine to its own brand's centroid
and `style_other` = cosine to the other brand's. The pair is what makes leakage
measurable (docs/04 §2): a brand A image that sits closer to B's centroid than
to A's has picked up the wrong adapter's look.

Embeddings are cached on disk by image content hash, so re-scoring a set after
a threshold change costs nothing. The cache key includes the model name -- a
cache built with one encoder must never be read by another.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MODEL = "google/siglip-so400m-patch14-384"
CACHE_DIR = Path("runs/cache/embeddings")


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def centroid(embeddings: np.ndarray) -> np.ndarray:
    """Normalized mean of normalized embeddings (docs/06 §3)."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(f"need a non-empty (N, D) array, got shape {embeddings.shape}")
    return l2_normalize(embeddings.mean(axis=0))


def cosine(embeddings: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Cosine of each row against one reference vector. Both must be normalized."""
    return np.asarray(embeddings, dtype=np.float32) @ np.asarray(reference, dtype=np.float32)


def style_scores(embedding: np.ndarray, centroids: dict[str, np.ndarray], brand: str) -> dict:
    """`style`, `style_other` and the nearest brand, for one image."""
    if brand not in centroids:
        raise ValueError(f"no centroid for brand {brand!r}; have {sorted(centroids)}")
    sims = {b: float(cosine(np.atleast_2d(embedding), c)[0]) for b, c in centroids.items()}
    others = {b: s for b, s in sims.items() if b != brand}
    nearest = max(sims, key=sims.get)
    return {
        "style": sims[brand],
        "style_other": max(others.values()) if others else float("nan"),
        "style_nearest_brand": nearest,
        "style_is_leak": nearest != brand,
    }


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class EmbeddingCache:
    """One `.npy` per (model, image content), so partial runs are never lost."""

    def __init__(self, directory: Path = CACHE_DIR, model_name: str = DEFAULT_MODEL) -> None:
        self.directory = Path(directory) / model_name.replace("/", "__")
        self.hits = 0
        self.misses = 0

    def _path(self, digest: str) -> Path:
        return self.directory / f"{digest}.npy"

    def get(self, digest: str) -> np.ndarray | None:
        path = self._path(digest)
        if path.exists():
            self.hits += 1
            return np.load(path)
        self.misses += 1
        return None

    def put(self, digest: str, vector: np.ndarray) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        np.save(self._path(digest), np.asarray(vector, dtype=np.float32))


class SiglipEmbedder:
    """SigLIP image encoder.

    `encode_fn` exists so the surrounding logic -- caching, centroids, leakage --
    is testable without downloading several gigabytes of weights. In production
    it is None and the real model is built on first use.
    """

    def __init__(
        self,
        encode_fn: Callable[[Sequence[Any]], np.ndarray] | None = None,
        *,
        model_name: str = DEFAULT_MODEL,
        device: str = "cuda",
        cache: EmbeddingCache | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._encode_fn = encode_fn
        self._model = None
        self._processor = None
        self.cache = cache if cache is not None else EmbeddingCache(model_name=model_name)

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self._model = AutoModel.from_pretrained(self.model_name, torch_dtype=torch.float16).to(self.device).eval()
        self._processor = AutoProcessor.from_pretrained(self.model_name)

    def encode(self, images: Sequence[Any]) -> np.ndarray:
        """L2-normalized embeddings for a list of PIL images."""
        if not images:
            raise ValueError("encode() needs at least one image")
        if self._encode_fn is not None:
            return l2_normalize(np.asarray(self._encode_fn(images), dtype=np.float32))
        self._load()
        torch = self._torch
        out = []
        for start in range(0, len(images), self.batch_size):
            batch = [im.convert("RGB") for im in images[start:start + self.batch_size]]
            with torch.no_grad():
                inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
                features = self._model.get_image_features(**inputs).float()
            out.append(features.cpu().numpy())
        return l2_normalize(np.concatenate(out, axis=0))

    def encode_paths(self, paths: Iterable[Path]) -> np.ndarray:
        """Embeddings for image files, reading the cache and filling it."""
        from PIL import Image

        paths = [Path(p) for p in paths]
        digests = [file_digest(p) for p in paths]
        vectors: list[np.ndarray | None] = [self.cache.get(d) for d in digests]

        todo = [i for i, v in enumerate(vectors) if v is None]
        if todo:
            images = []
            for i in todo:
                with Image.open(paths[i]) as im:
                    images.append(im.convert("RGB"))
            fresh = self.encode(images)
            for slot, i in enumerate(todo):
                vectors[i] = fresh[slot]
                self.cache.put(digests[i], fresh[slot])
        return np.stack([np.asarray(v, dtype=np.float32) for v in vectors])


def training_image_paths(brand_id: str, brands_dir: Path) -> list[Path]:
    from brandforge.data.kit import IMAGE_SUFFIXES

    train_dir = Path(brands_dir) / brand_id / "train"
    if not train_dir.is_dir():
        raise ValueError(f"no training images at {train_dir}")
    paths = sorted(p for p in train_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"no training images at {train_dir}")
    return paths


def brand_centroids(brand_ids: Sequence[str], embedder: SiglipEmbedder, brands_dir: Path) -> dict[str, np.ndarray]:
    """The style reference for each brand, from its own training images only."""
    return {b: centroid(embedder.encode_paths(training_image_paths(b, brands_dir))) for b in brand_ids}
